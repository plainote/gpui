use super::{FrameQueries, WgpuResources};
use gpui::{DevicePixels, GLASS_BLUR_PASSES, Glass, GlassBlurPass, Scene, Size};

pub(super) struct GlassPipelines {
    pub(super) shape: wgpu::RenderPipeline,
    pub(super) downsample: wgpu::RenderPipeline,
    pub(super) upsample: wgpu::RenderPipeline,
    pub(super) present: wgpu::RenderPipeline,
}

pub(super) struct GlassTarget {
    pub(super) view: wgpu::TextureView,
    pub(super) sample: wgpu::BindGroup,
}

impl GlassTarget {
    fn new(
        resources: &WgpuResources,
        format: wgpu::TextureFormat,
        size: Size<DevicePixels>,
    ) -> Self {
        let texture = resources.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("glass_target"),
            size: wgpu::Extent3d {
                width: size.width.0 as u32,
                height: size.height.0 as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sample = resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glass_sample"),
                layout: &resources.bind_group_layouts.texture,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&resources.atlas_sampler),
                    },
                ],
            });
        Self { view, sample }
    }
}

pub(super) struct GlassTargets {
    pub(super) size: Size<DevicePixels>,
    pub(super) color: GlassTarget,
    pyramid: [GlassTarget; 7],
    pub(super) glass_samples: wgpu::BindGroup,
}

impl GlassTargets {
    pub(super) fn new(
        resources: &WgpuResources,
        format: wgpu::TextureFormat,
        size: Size<DevicePixels>,
    ) -> Self {
        let pyramid = GLASS_BLUR_PASSES
            .map(|pass| GlassTarget::new(resources, format, pass.target_size(size)));
        let glass_samples = glass_samples(resources, &pyramid[6].view, &pyramid[0].view);
        Self {
            size,
            color: GlassTarget::new(resources, format, size),
            pyramid,
            glass_samples,
        }
    }

    pub(super) fn blur(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &GlassPipelines,
        queries: &mut Option<&mut (dyn FrameQueries + 'static)>,
        #[cfg(test)] draws: &mut super::GlassTestDraws,
    ) {
        let mut source = &self.color.sample;
        for (pass, target) in GLASS_BLUR_PASSES.into_iter().zip(&self.pyramid) {
            let pipeline = match pass {
                GlassBlurPass::Downsample(_) => &pipelines.downsample,
                GlassBlurPass::Upsample(_) => &pipelines.upsample,
            };
            fullscreen_pass(encoder, &target.view, pipeline, source, queries);
            #[cfg(test)]
            match pass {
                GlassBlurPass::Downsample(_) => draws.downsample += 1,
                GlassBlurPass::Upsample(_) => draws.upsample += 1,
            }

            source = &target.sample;
        }
    }
}

fn glass_samples(
    resources: &WgpuResources,
    blurred: &wgpu::TextureView,
    light: &wgpu::TextureView,
) -> wgpu::BindGroup {
    resources
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glass_samples"),
            layout: &resources.bind_group_layouts.glass_textures,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(blurred),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&resources.atlas_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(light),
                },
            ],
        })
}

pub(super) fn glass_uses_pyramid(shapes: &[Glass]) -> bool {
    shapes.iter().any(|shape| !shape.is_opaque())
}

pub(super) fn placeholder(resources: &WgpuResources) -> wgpu::BindGroup {
    // Opaque shapes require texture bindings but never read them.
    let texture = resources.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("opaque_glass_placeholder"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    glass_samples(resources, &view, &view)
}

pub(super) fn glass_quad_limit(scene: &Scene, glass_start: usize, quad_start: usize) -> usize {
    // At equal scene order, quads precede glass.
    scene
        .glass
        .get(glass_start)
        .map_or(scene.quads.len(), |glass| {
            quad_start + scene.quads[quad_start..].partition_point(|quad| quad.order <= glass.order)
        })
}

pub(super) fn fullscreen_pipeline(
    device: &wgpu::Device,
    texture_layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    shader: &wgpu::ShaderModule,
    fragment: &str,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(fragment),
        bind_group_layouts: &[Some(texture_layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fragment),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_glass_blur"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

pub(super) fn fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    source: &wgpu::BindGroup,
    queries: &mut Option<&mut (dyn FrameQueries + 'static)>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("glass_fullscreen"),
        timestamp_writes: queries
            .as_deref_mut()
            .and_then(|queries| queries.timestamp_writes()),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
            depth_slice: None,
        })],
        ..Default::default()
    });
    if let Some(queries) = queries.as_deref_mut() {
        queries.pass_began(&mut pass);
    }
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, source, &[]);
    pass.draw(0..3, 0..1);
    end_pass(pass, queries);
}

pub(super) fn begin_scene_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    clear_color: Option<wgpu::Color>,
    preserve_depth: bool,
    queries: &mut Option<&mut (dyn FrameQueries + 'static)>,
) -> wgpu::RenderPass<'a> {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("main_pass"),
        timestamp_writes: queries
            .as_deref_mut()
            .and_then(|queries| queries.timestamp_writes()),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            resolve_target: None,
            ops: wgpu::Operations {
                load: clear_color.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear),
                store: wgpu::StoreOp::Store,
            },
            depth_slice: None,
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: clear_color.map_or(wgpu::LoadOp::Load, |_| wgpu::LoadOp::Clear(0.0)),
                store: if preserve_depth {
                    wgpu::StoreOp::Store
                } else {
                    wgpu::StoreOp::Discard
                },
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    if let Some(queries) = queries.as_deref_mut() {
        queries.pass_began(&mut pass);
    }
    pass
}

pub(super) fn end_pass(
    mut pass: wgpu::RenderPass<'_>,
    queries: &mut Option<&mut (dyn FrameQueries + 'static)>,
) {
    if let Some(queries) = queries.as_deref_mut() {
        queries.pass_ending(&mut pass);
    }
}
