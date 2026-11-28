//! The entity outline (`LevelRenderer.entityOutlineTarget`): the glowing entities'
//! silhouettes in their team colours, drawn without depth so walls do not hide them
//! (`RenderTypes.outline`), the `entity_outline` post chain over them (`entity_sobel`, then
//! `entity_outline_box_blur` across and up). The upward blur blends directly onto the
//! frame after the hand (`LevelRenderer.blitEntityOutline`).
use glam::{DVec2, Mat4, Vec2, Vec3};

use super::Vertex;

/// `entityOutlineTarget`'s `GpuFormat.RGBA8_UNORM`.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Bounds the three post draws, or returns `None` to draw over the whole viewport.
fn post_scissor(
    silhouettes: &[Vertex],
    size: [u32; 2],
    projection: Option<Mat4>,
    posed_quads: u32,
) -> Option<[u32; 4]> {
    let projection = projection?;
    if posed_quads != 0 || !(4..=2048).contains(&silhouettes.len()) || size.contains(&0) {
        return None;
    }
    if !projection.is_finite() {
        return None;
    }
    let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for v in silhouettes {
        let p = Vec3::from_array(v.pos);
        if !p.is_finite() {
            return None;
        }
        min = min.min(p);
        max = max.max(p);
    }
    let abs_projection = Mat4::from_cols_array(&projection.to_cols_array().map(f32::abs));
    let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
    // With positive w, each projected coordinate is a w-weighted average of the corners'.
    for i in 0..8 {
        let p = Vec3::new(
            [min.x, max.x][i & 1],
            [min.y, max.y][i >> 1 & 1],
            [min.z, max.z][i >> 2],
        )
        .extend(1.0);
        let clip = projection * p;
        // Allow for different f32 dot-product evaluation on CPU and GPU, even with cancellation.
        // With |NDC| <= 4, this keeps the resulting projection error under half a pixel.
        let error = (abs_projection * p.abs()).max_element().max(1.0) * (16.0 * f32::EPSILON);
        if !clip.is_finite()
            || !error.is_finite()
            || clip.w <= error
            || clip.z <= error
            || clip.w - clip.z <= 2.0 * error
            || error / clip.w > 0.125 / size[0].max(size[1]) as f32
        {
            return None;
        }
        let ndc = Vec2::new(clip.x, -clip.y) / clip.w; // Framebuffer y runs down.
        if ndc.abs().max_element() > 4.0 {
            return None;
        }
        lo = lo.min(ndc);
        hi = hi.max(ndc);
    }
    if lo.cmpge(hi).any() || lo.cmpge(Vec2::ONE).any() || hi.cmple(Vec2::NEG_ONE).any() {
        return None;
    }
    let extent = DVec2::new(f64::from(size[0]), f64::from(size[1]));
    let pixel = |ndc: Vec2| (ndc.as_dvec2() + 1.0) * 0.5 * extent;
    let clamped = |p: DVec2| p.clamp(DVec2::ZERO, extent).as_uvec2().to_array();
    // One Sobel texel, two blur texels per axis, and one for raster/rounding safety.
    let [x, y] = clamped(pixel(lo).floor() - 4.0);
    let [r, b] = clamped(pixel(hi).ceil() + 4.0);
    (x < r && y < b && (x != 0 || y != 0 || [r, b] != size)).then(|| [x, y, r - x, b - y])
}

struct Targets {
    size: [u32; 2],
    /// `entityOutlineTarget`.
    outline: wgpu::TextureView,
    /// The chain's `swap` target.
    swap: wgpu::TextureView,
    /// What each pass reads: outline (nearest), swap (bilinear), outline (bilinear).
    groups: [wgpu::BindGroup; 3],
}

pub(super) struct EntityOutline {
    silhouette: wgpu::RenderPipeline,
    /// Sobel, blur across, and blur up with blending onto the frame.
    passes: [wgpu::RenderPipeline; 3],
    layout: wgpu::BindGroupLayout,
    nearest: wgpu::Sampler,
    bilinear: wgpu::Sampler,
    vertices: wgpu::Buffer,
    capacity: u64,
    quads: u32,
    /// The silhouettes posed on the GPU: first vertex in the entity buffer, quads.
    posed: (u32, u32),
    post_scissor: Option<[u32; 4]>,
    targets: Option<Targets>,
    /// The size its targets had no room at (#13624): not tried again there until no entity
    /// glows.
    no_room: Option<[u32; 2]>,
}

impl EntityOutline {
    /// `entity` draws the silhouettes with the entity shader's vertex stage and
    /// `fs_outline`; `format` is what it draws onto (`Renderer::overlay_format`).
    pub(super) fn new(
        device: &wgpu::Device,
        entity: (
            &wgpu::ShaderModule,
            &wgpu::PipelineLayout,
            &[Option<wgpu::VertexBufferLayout>],
        ),
        format: wgpu::TextureFormat,
    ) -> Self {
        let (entity_shader, entity_layout, entity_vertex) = entity;
        // RenderPipelines.OUTLINE_NO_CULL: no depth test, the colour replaced.
        let silhouette = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Entity outline silhouettes"),
            layout: Some(entity_layout),
            vertex: wgpu::VertexState {
                module: entity_shader,
                entry_point: Some("vs_entity"),
                compilation_options: Default::default(),
                buffers: entity_vertex,
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: entity_shader,
                entry_point: Some("fs_outline"),
                compilation_options: Default::default(),
                targets: &[Some(FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Entity outline"),
            source: wgpu::ShaderSource::Wgsl(include_str!("entity_outline.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Entity outline bindings"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Entity outline"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pass = |entry: &str, target: wgpu::ColorTargetState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_quad"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(target)],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        // BlendFunction.ENTITY_OUTLINE_BLIT over the colour only (write mask 7).
        let blit = wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            write_mask: wgpu::ColorWrites::COLOR,
        };
        let sampler = |label, filter| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                mag_filter: filter,
                min_filter: filter,
                ..Default::default()
            })
        };
        Self {
            silhouette,
            passes: [
                pass("fs_sobel", FORMAT.into()),
                pass("fs_blur_x", FORMAT.into()),
                pass("fs_blur_y_blit", blit),
            ],
            layout,
            nearest: sampler("Entity outline nearest", wgpu::FilterMode::Nearest),
            bilinear: sampler("Entity outline bilinear", wgpu::FilterMode::Linear),
            vertices: Self::vertex_buffer(device, 256),
            capacity: 256,
            quads: 0,
            posed: (0, 0),
            post_scissor: None,
            targets: None,
            no_room: None,
        }
    }

    fn vertex_buffer(device: &wgpu::Device, capacity: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Entity outline vertices"),
            size: capacity * std::mem::size_of::<Vertex>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Uploads this frame's silhouettes (`LevelRenderer.currentFrameRendersEntityOutline`
    /// when there are any) and sizes the targets like the window. A frame with
    /// none gives the targets' video memory back until an entity glows again.
    /// `posed`: where the silhouettes posed on the GPU start in the entity
    /// buffer (`entity_skin`'s outline jobs), and how many quads they are.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut super::upload::Uploads,
        encoder: &mut wgpu::CommandEncoder,
        silhouettes: &[Vertex],
        posed: (u32, u32),
        size: [u32; 2],
        projection: Option<Mat4>,
    ) {
        self.post_scissor = post_scissor(silhouettes, size, projection, posed.1);
        self.quads = (silhouettes.len() / 4) as u32;
        self.posed = posed;
        if self.quads == 0 && posed.1 == 0 {
            self.targets = None;
            self.no_room = None;
            return;
        }
        let vertices = silhouettes.len() as u64;
        if vertices > self.capacity {
            // Without the room for more (#13624) the old buffer stays and this frame outlines
            // only the silhouettes posed on the GPU.
            let capacity = vertices.next_power_of_two();
            match super::frame_targets::made(device, super::frame_targets::Kind::Outline, || {
                Self::vertex_buffer(device, capacity)
            }) {
                Some(buffer) => {
                    self.capacity = capacity;
                    self.vertices = buffer;
                }
                None => {
                    self.quads = 0;
                    if posed.1 == 0 {
                        return;
                    }
                }
            }
        }
        if self.quads > 0 {
            uploads.buffer(
                encoder,
                &self.vertices,
                0,
                bytemuck::cast_slice(silhouettes),
            );
        }
        if self.targets.as_ref().is_some_and(|t| t.size == size) || self.no_room == Some(size) {
            return;
        }
        // Without the room for them the outline is left out (`draw`); the old ones go first.
        self.targets = None;
        self.targets =
            super::frame_targets::made(device, super::frame_targets::Kind::Outline, || {
                self.targets_at(device, size)
            });
        self.no_room = self.targets.is_none().then_some(size);
    }

    fn targets_at(&self, device: &wgpu::Device, size: [u32; 2]) -> Targets {
        let texture = |label| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let outline = texture("Entity outline");
        let swap = texture("Entity outline swap");
        let group = |view: &wgpu::TextureView, sampler: &wgpu::Sampler| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Entity outline pass"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            })
        };
        let groups = [
            group(&outline, &self.nearest),
            group(&swap, &self.bilinear),
            group(&outline, &self.bilinear),
        ];
        Targets {
            size,
            outline,
            swap,
            groups,
        }
    }

    /// `LevelRenderer.executeOutline`, the post chain and `blitEntityOutline` onto `frame`.
    pub(super) fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::TextureView,
        entity_group: &wgpu::BindGroup,
        indices: &wgpu::Buffer,
        entities: &wgpu::Buffer,
        mut timing: Option<&mut super::pack_timing::PassTiming>,
    ) {
        let Some(t) = self
            .targets
            .as_ref()
            .filter(|_| self.quads > 0 || self.posed.1 > 0)
        else {
            return;
        };
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        {
            let mut pass = begin(
                encoder,
                "Entity outline",
                &t.outline,
                clear,
                timing.as_deref_mut(),
            );
            pass.set_pipeline(&self.silhouette);
            pass.set_bind_group(0, entity_group, &[]);
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            if self.quads > 0 {
                pass.set_vertex_buffer(0, self.vertices.slice(..));
                pass.draw_indexed(0..self.quads * 6, 0, 0..1);
            }
            let (first, quads) = self.posed;
            if quads > 0 {
                pass.set_vertex_buffer(0, entities.slice(..));
                pass.draw_indexed(0..quads * 6, first as i32, 0..1);
            }
        }
        // The final pass blends the upward blur without a round trip through swap.
        let steps = [
            ("Entity outline sobel", &t.swap, clear),
            ("Entity outline blur across", &t.outline, clear),
            ("Entity outline blur up + blit", frame, wgpu::LoadOp::Load),
        ];
        for (i, (label, view, load)) in steps.into_iter().enumerate() {
            let mut pass = begin(encoder, label, view, load, timing.as_deref_mut());
            pass.set_pipeline(&self.passes[i]);
            pass.set_bind_group(0, &t.groups[i], &[]);
            if let Some([x, y, width, height]) = self.post_scissor {
                pass.set_scissor_rect(x, y, width, height);
            }
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    #[test]
    fn metal_outline_post_scissor_cpu() {
        let quad = |[left, bottom]: [f32; 2], [right, top]: [f32; 2]| {
            [[left, bottom], [right, bottom], [right, top], [left, top]].map(|[x, y]| Vertex {
                pos: [x, y, 0.5],
                ..Vertex::zeroed()
            })
        };
        let size = [160, 96];
        let identity = Some(Mat4::IDENTITY);
        let bounds = |verts: &[Vertex]| post_scissor(verts, size, identity, 0);
        let inside = quad([-0.5, 0.25], [0.25, 0.5]);
        let fractional = quad([-0.51, 0.24], [0.26, 0.49]);
        let clipped = quad([-1.25, -0.5], [-0.5, 1.25]);
        assert_eq!(bounds(&inside), Some([36, 20, 68, 20]));
        assert_eq!(bounds(&fractional), Some([35, 20, 70, 21]));
        assert_eq!(bounds(&clipped), Some([0, 0, 44, 76]));
        let mut scaled_w = Mat4::IDENTITY;
        scaled_w.w_axis.w = 2.0;
        let doubled = quad([-1.0, 0.5], [0.5, 1.0]);
        let projected = post_scissor(&doubled, size, Some(scaled_w), 0);
        assert_eq!(projected, bounds(&inside));

        assert_eq!(post_scissor(&inside, size, None, 0), None);
        assert_eq!(post_scissor(&inside, size, identity, 1), None);
        assert_eq!(bounds(&[]), None);
        let mut large = [inside[0]; 2049];
        large[..4].copy_from_slice(&inside);
        assert_eq!(bounds(&large), None);
        assert_eq!(bounds(&quad([1.01, 0.25], [1.25, 0.5])), None);
        assert_eq!(bounds(&quad([-1.0, -1.0], [1.0, 1.0])), None);

        let mut invalid = inside;
        // The renderer uses reversed Z: z = w at the near plane.
        invalid[0].pos[2] = 1.01;
        assert_eq!(bounds(&invalid), None);
        invalid[0].pos[2] = -0.01;
        assert_eq!(bounds(&invalid), None);
        invalid[0].pos[2] = f32::NAN;
        assert_eq!(bounds(&invalid), None);

        // This projects back to the same rectangle, but the dot product cancels large terms.
        let offset = 1_048_576.0;
        let far = inside.map(|mut v| {
            v.pos[0] += offset;
            v
        });
        let cancel = Mat4::from_translation(Vec3::new(-offset, 0.0, 0.0));
        assert_eq!(post_scissor(&far, size, Some(cancel), 0), None);
    }
}

fn begin<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
    timing: Option<&mut super::pack_timing::PassTiming>,
) -> wgpu::RenderPass<'e> {
    let attachments = [Some(wgpu::RenderPassColorAttachment {
        view,
        resolve_target: None,
        depth_slice: None,
        ops: wgpu::Operations {
            load,
            store: wgpu::StoreOp::Store,
        },
    })];
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        timestamp_writes: timing.and_then(|t| t.writes(label)),
        color_attachments: &attachments,
        ..Default::default()
    })
}
