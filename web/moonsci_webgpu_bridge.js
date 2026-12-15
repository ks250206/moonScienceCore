/**
 * moonScienceCore WebGPU Browser & Deno Bridge (ES Module, zero dependencies).
 *
 * Executes any WGSL compute shader exported by `@gpu.wgsl_shader(name)` directly on
 * `navigator.gpu` in Chrome, Edge, Safari, Firefox Nightly, or Deno — enabling
 * GPU-accelerated scientific computing from MoonBit JS/WASM builds in the browser.
 *
 * Usage:
 *   import { MoonSciWebGpuBridge } from './moonsci_webgpu_bridge.js';
 *   const gpu = await MoonSciWebGpuBridge.create();
 *   gpu.dispatch('heat2d_step', wgslSource, [uIn, uOut, params], [gx, gy, 1]);
 *   const out = await gpu.readFloat32(uOut, nx * ny);
 */

export class MoonSciWebGpuBridge {
  /** @param {GPUAdapter} adapter @param {GPUDevice} device */
  constructor(adapter, device) {
    this.adapter = adapter;
    this.device = device;
    /** @type {Map<string, GPUComputePipeline>} */
    this.pipelines = new Map();
  }

  /**
   * Initializes a WebGPU adapter and device via `navigator.gpu`.
   * @param {GPURequestAdapterOptions} [options]
   * @returns {Promise<MoonSciWebGpuBridge>}
   */
  static async create(options = { powerPreference: 'high-performance' }) {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      throw new Error('WebGPU is not available in this browser/runtime (navigator.gpu missing).');
    }
    const adapter = await navigator.gpu.requestAdapter(options);
    if (!adapter) {
      throw new Error('WebGPU adapter request returned null.');
    }
    const device = await adapter.requestDevice();
    return new MoonSciWebGpuBridge(adapter, device);
  }

  /** @returns {string} */
  deviceInfo() {
    const info = this.adapter.info || {};
    return [info.vendor, info.architecture, info.device, info.description]
      .filter(Boolean)
      .join(' ') || 'Browser WebGPU Device';
  }

  /**
   * Compiles and caches a WGSL compute shader pipeline.
   * Note: With `layout: 'auto'` (default), WebGPU only includes bindings statically
   * referenced by the shader entry point. Pass an explicit `pipelineLayout` if a custom
   * shader declares unused bindings that callers still wish to bind.
   * @param {string} key
   * @param {string} wgslCode
   * @param {string} [entryPoint='main']
   * @param {GPUPipelineLayout | 'auto'} [layout='auto']
   * @returns {GPUComputePipeline}
   */
  getPipeline(key, wgslCode, entryPoint = 'main', layout = 'auto') {
    const cacheKey = `${entryPoint}\0${key}\0${wgslCode}`;
    let pipe = layout === 'auto' ? this.pipelines.get(cacheKey) : undefined;
    if (!pipe) {
      const module = this.device.createShaderModule({ code: wgslCode });
      pipe = this.device.createComputePipeline({
        layout,
        compute: { module, entryPoint },
      });
      if (layout === 'auto') {
        this.pipelines.set(cacheKey, pipe);
      }
    }
    return pipe;
  }

  /**
   * Executes `fn` inside a WebGPU `'validation'` error scope and throws if a validation
   * error was recorded on the device.
   * @template T
   * @param {() => T | Promise<T>} fn
   * @returns {Promise<T>}
   */
  async withValidationScope(fn) {
    this.device.pushErrorScope('validation');
    let result;
    try {
      result = await fn();
    } finally {
      const err = await this.device.popErrorScope();
      if (err) {
        throw new Error(`WebGPU validation error: ${err.message}`);
      }
    }
    return result;
  }

  /**
   * Creates a GPU storage buffer initialized from a Float32Array or Uint32Array.
   * @param {Float32Array | Uint32Array} data
   * @returns {GPUBuffer}
   */
  createStorageBuffer(data) {
    const byteLength = Math.max(4, Math.ceil(data.byteLength / 4) * 4);
    const buf = this.device.createBuffer({
      size: byteLength,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
    return buf;
  }

  /**
   * Creates an uninitialized GPU storage buffer for shader outputs.
   * @param {number} floatCount
   * @returns {GPUBuffer}
   */
  createOutputBuffer(floatCount) {
    const byteLength = Math.max(4, floatCount * 4);
    return this.device.createBuffer({
      size: byteLength,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
  }

  /**
   * Creates a 16-byte-aligned GPU uniform buffer from Uint32Array words.
   * @param {Uint32Array | number[]} words
   * @returns {GPUBuffer}
   */
  createUniformBuffer(words) {
    const arr = words instanceof Uint32Array ? words : new Uint32Array(words);
    const paddedLen = Math.max(4, Math.ceil(arr.length / 4) * 4);
    const padded = new Uint32Array(paddedLen);
    padded.set(arr);
    const buf = this.device.createBuffer({
      size: padded.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, padded);
    return buf;
  }

  /**
   * Packs a JS number as IEEE-754 float32 bits (`u32`) matching `gpu::f64_bits`.
   * @param {number} value
   * @returns {number}
   */
  static f32Bits(value) {
    const f = new Float32Array(1);
    const u = new Uint32Array(f.buffer);
    f[0] = value;
    return u[0];
  }

  /**
   * Encodes a single compute pass onto an existing GPUCommandEncoder (for multi-pass batching).
   * @param {GPUCommandEncoder} encoder
   * @param {GPUComputePipeline} pipeline
   * @param {GPUBuffer[]} bindings
   * @param {[number, number?, number?]} workgroups
   */
  encodeDispatch(encoder, pipeline, bindings, workgroups) {
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: bindings.map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroups[0], workgroups[1] ?? 1, workgroups[2] ?? 1);
    pass.end();
  }

  /**
   * Dispatches a shader immediately in a single command submission.
   * @param {string} key
   * @param {string} wgslCode
   * @param {GPUBuffer[]} bindings
   * @param {[number, number?, number?]} workgroups
   */
  dispatch(key, wgslCode, bindings, workgroups) {
    const pipeline = this.getPipeline(key, wgslCode);
    const encoder = this.device.createCommandEncoder();
    this.encodeDispatch(encoder, pipeline, bindings, workgroups);
    this.device.queue.submit([encoder.finish()]);
  }

  /**
   * Executes a multi-step ping-pong simulation (e.g. `heat2d_step`, `allen_cahn2d_step`)
   * in ONE single WebGPU command submission with zero CPU round-trips.
   * @param {string} key
   * @param {string} wgslCode
   * @param {GPUBuffer} bufA
   * @param {GPUBuffer} bufB
   * @param {GPUBuffer} uniformBuf
   * @param {number} steps
   * @param {[number, number?, number?]} workgroups
   * @returns {GPUBuffer} The buffer holding the final step result (`bufA` or `bufB`).
   */
  dispatchPingPong(key, wgslCode, bufA, bufB, uniformBuf, steps, workgroups) {
    const pipeline = this.getPipeline(key, wgslCode);
    const encoder = this.device.createCommandEncoder();
    const layout = pipeline.getBindGroupLayout(0);
    const bgAB = this.device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: bufA } },
        { binding: 1, resource: { buffer: bufB } },
        { binding: 2, resource: { buffer: uniformBuf } },
      ],
    });
    const bgBA = this.device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: bufB } },
        { binding: 1, resource: { buffer: bufA } },
        { binding: 2, resource: { buffer: uniformBuf } },
      ],
    });
    for (let s = 0; s < steps; s++) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, (s & 1) === 0 ? bgAB : bgBA);
      pass.dispatchWorkgroups(workgroups[0], workgroups[1] ?? 1, workgroups[2] ?? 1);
      pass.end();
    }
    this.device.queue.submit([encoder.finish()]);
    return (steps & 1) === 1 ? bufB : bufA;
  }

  /**
   * Reads a GPU storage buffer back to CPU as a `Float32Array`.
   * @param {GPUBuffer} buffer
   * @param {number} floatCount
   * @returns {Promise<Float32Array>}
   */
  async readFloat32(buffer, floatCount) {
    const byteSize = floatCount * 4;
    const staging = this.device.createBuffer({
      size: Math.max(4, byteSize),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, byteSize);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = new Float32Array(staging.getMappedRange(0, byteSize).slice(0));
    staging.unmap();
    staging.destroy();
    return copy;
  }

  /** Destroys the underlying WebGPU device. */
  destroy() {
    this.pipelines.clear();
    this.device.destroy();
  }
}

export default MoonSciWebGpuBridge;
