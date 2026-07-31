import {
  PALETTES,
  PALETTE_ORDER,
  PALETTE_TEXTURE_WIDTH,
  createPaletteTextureData
} from './color.js?v=palette-lut-1';

function align(value, alignment) {
  return Math.ceil(value / alignment) * alignment;
}

export class WebGpuBackend {
  constructor(canvas) {
    this.canvas = canvas;
    this.ready = false;
  }

  async initialize() {
    if (!navigator.gpu) throw new Error('WebGPU is unavailable');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('The browser did not expose a WebGPU adapter');
    this.adapterInfo = adapter.info || {};
    this.device = await adapter.requestDevice();
    this.device.lost.then(info => {
      this.ready = false;
      this.deviceLostReason = info?.message || 'WebGPU device lost';
    });
    this.context = this.canvas.getContext('webgpu');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.format, alphaMode: 'opaque' });
    const loadShader = async url => {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`Failed to load WGSL: ${response.status}`);
      return response.text();
    };
    const [rawShaderSource, rawDeepShaderSource, colorFunctions] = await Promise.all([
      loadShader('./shaders/mandelbrot-f32.wgsl?v=palette-lut-1'),
      loadShader('./shaders/mandelbrot-deep.wgsl?v=palette-lut-1'),
      loadShader('./shaders/color-palettes.wgsl?v=palette-lut-1')
    ]);
    const shaderSource = rawShaderSource.replace('// __COLOR_FUNCTIONS__', colorFunctions);
    const deepShaderSource = rawDeepShaderSource.replace('// __COLOR_FUNCTIONS__', colorFunctions);
    const module = this.device.createShaderModule({ code: shaderSource });
    const deepModule = this.device.createShaderModule({ code: deepShaderSource });
    const [compilation, deepCompilation] = await Promise.all([module.getCompilationInfo(), deepModule.getCompilationInfo()]);
    const errors = [...compilation.messages, ...deepCompilation.messages].filter(message => message.type === 'error');
    if (errors.length) throw new Error(errors.map(error => `${error.lineNum}:${error.linePos} ${error.message}`).join(' | '));
    this.bindGroupLayout = this.device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }]
    });
    this.paletteBindGroupLayout = this.device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } }
    ] });
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.bindGroupLayout, this.paletteBindGroupLayout] });
    this.pipeline = this.device.createRenderPipeline({
      layout,
      vertex: { module, entryPoint: 'vertexMain' },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' }
    });
    this.deepBindGroupLayout = this.device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } }
    ] });
    const deepLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.deepBindGroupLayout, this.paletteBindGroupLayout] });
    this.deepPipeline = this.device.createRenderPipeline({
      layout: deepLayout,
      vertex: { module: deepModule, entryPoint: 'vertexMain' },
      fragment: { module: deepModule, entryPoint: 'fragmentMain', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' }
    });
    this.uniformBuffer = this.device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bindGroup = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }]
    });
    this.deepUniformBuffer = this.device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniformData = new ArrayBuffer(48);
    this.uniformFloats = new Float32Array(this.uniformData);
    this.uniformUnsigned = new Uint32Array(this.uniformData);
    this.deepUniformData = new ArrayBuffer(48);
    this.deepUniformFloats = new Float32Array(this.deepUniformData);
    this.deepUniformIntegers = new Int32Array(this.deepUniformData);
    this.deepUniformUnsigned = new Uint32Array(this.deepUniformData);
    this.paletteTexture = this.device.createTexture({
      size: [PALETTE_TEXTURE_WIDTH, PALETTE_ORDER.length],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
    });
    this.device.queue.writeTexture(
      { texture: this.paletteTexture },
      createPaletteTextureData(),
      { bytesPerRow: PALETTE_TEXTURE_WIDTH * 4, rowsPerImage: PALETTE_ORDER.length },
      [PALETTE_TEXTURE_WIDTH, PALETTE_ORDER.length]
    );
    this.paletteSampler = this.device.createSampler({
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear'
    });
    this.paletteBindGroup = this.device.createBindGroup({
      layout: this.paletteBindGroupLayout,
      entries: [
        { binding: 0, resource: this.paletteTexture.createView() },
        { binding: 1, resource: this.paletteSampler }
      ]
    });
    this.ready = true;
    return this.adapterInfo;
  }

  configureDeep(referenceOrbit) {
    if (this.deepReferenceBuffer) this.deepReferenceBuffer.destroy();
    this.deepReferenceBuffer = this.device.createBuffer({
      size: Math.max(16, referenceOrbit.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    });
    this.device.queue.writeBuffer(this.deepReferenceBuffer, 0, referenceOrbit);
    this.deepBindGroup = this.device.createBindGroup({
      layout: this.deepBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.deepUniformBuffer } },
        { binding: 1, resource: { buffer: this.deepReferenceBuffer } }
      ]
    });
  }

  writeParams(view, width, height, maxIter, palette) {
    const data = this.uniformData;
    const floats = this.uniformFloats;
    const integers = this.uniformUnsigned;
    floats[0] = view.centerX;
    floats[1] = view.centerY;
    floats[2] = view.scale;
    floats[3] = width / height;
    floats[4] = width;
    floats[5] = height;
    floats[6] = view.offsetX || 0;
    floats[7] = view.offsetY || 0;
    integers[8] = maxIter;
    integers[9] = PALETTES[palette] ?? PALETTES.classic;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, data);
  }

  writeDeepParams(view, width, height, maxIter, palette) {
    const data = this.deepUniformData;
    const floats = this.deepUniformFloats;
    const integers = this.deepUniformIntegers;
    const unsigned = this.deepUniformUnsigned;
    floats[0] = view.scaleMantissa;
    integers[1] = view.scaleExponent;
    floats[2] = width / height;
    unsigned[3] = maxIter;
    floats[4] = width;
    floats[5] = height;
    floats[6] = view.offsetX || 0;
    floats[7] = view.offsetY || 0;
    unsigned[8] = PALETTES[palette] ?? PALETTES.classic;
    this.device.queue.writeBuffer(this.deepUniformBuffer, 0, data);
  }

  encodeRender(encoder, targetView, precision) {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: targetView,
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store'
      }]
    });
    const deep = precision === 'deep';
    pass.setPipeline(deep ? this.deepPipeline : this.pipeline);
    pass.setBindGroup(0, deep ? this.deepBindGroup : this.bindGroup);
    pass.setBindGroup(1, this.paletteBindGroup);
    pass.draw(3);
    pass.end();
  }

  async render(view, width, height, maxIter, precision = 'fp32', palette = 'classic') {
    if (!this.ready) throw new Error(this.deviceLostReason || 'WebGPU is not ready');
    if (precision === 'deep') this.writeDeepParams(view, width, height, maxIter, palette);
    else this.writeParams(view, width, height, maxIter, palette);
    const encoder = this.device.createCommandEncoder();
    this.encodeRender(encoder, this.context.getCurrentTexture().createView(), precision);
    this.device.queue.submit([encoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    return { log2Scale: view.log2Scale };
  }

  async readFrame(view, width, height, maxIter, precision = 'fp32', palette = 'classic') {
    if (!this.ready) throw new Error('WebGPU is not ready');
    if (precision === 'deep') this.writeDeepParams(view, width, height, maxIter, palette);
    else this.writeParams(view, width, height, maxIter, palette);
    const texture = this.device.createTexture({
      size: [width, height],
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC
    });
    const bytesPerRow = align(width * 4, 256);
    const readBuffer = this.device.createBuffer({
      size: bytesPerRow * height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });
    const encoder = this.device.createCommandEncoder();
    this.encodeRender(encoder, texture.createView(), precision);
    encoder.copyTextureToBuffer({ texture }, { buffer: readBuffer, bytesPerRow, rowsPerImage: height }, [width, height]);
    this.device.queue.submit([encoder.finish()]);
    await readBuffer.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(readBuffer.getMappedRange());
    const rgba = new Uint8ClampedArray(width * height * 4);
    const bgra = this.format.startsWith('bgra');
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const source = y * bytesPerRow + x * 4;
        const target = (y * width + x) * 4;
        rgba[target] = mapped[source + (bgra ? 2 : 0)];
        rgba[target + 1] = mapped[source + 1];
        rgba[target + 2] = mapped[source + (bgra ? 0 : 2)];
        rgba[target + 3] = mapped[source + 3];
      }
    }
    readBuffer.unmap();
    readBuffer.destroy();
    texture.destroy();
    return rgba;
  }
}
