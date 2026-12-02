package de.fabmax.kool.pipeline.backend.wgpu

import de.fabmax.kool.pipeline.GpuBuffer
import de.fabmax.kool.util.Buffer
import de.fabmax.kool.util.Float32Buffer
import de.fabmax.kool.util.Int32Buffer
import de.fabmax.kool.util.Uint16Buffer
import io.ygdrasil.webgpu.BufferDescriptor
import io.ygdrasil.webgpu.GPUBufferUsage

/**
 * [buffer]'s GPU buffer, made where it is not yet with every use its usage names: bound as storage, drawn from as vertices,
 * instances or indices, or read as a draw's arguments. Whichever binds or draws it first makes it, so a buffer a compute
 * shader fills and a draw reads is one buffer.
 */
internal fun GPUBackend.gpuBufferOf(buffer: GpuBuffer, label: String, info: String?): GpuBufferWgpu =
    buffer.gpuBuffer as GpuBufferWgpu? ?: createBuffer(
        BufferDescriptor(
            label = label,
            size = (buffer.size * buffer.type.byteSize).toULong(),
            usage = buildSet {
                add(GPUBufferUsage.Storage)
                add(GPUBufferUsage.CopySrc)
                add(GPUBufferUsage.CopyDst)
                if (buffer.usage.isIndirect) add(GPUBufferUsage.Indirect)
                if (buffer.usage.isVertex || buffer.usage.isInstance) add(GPUBufferUsage.Vertex)
                if (buffer.usage.isIndex) add(GPUBufferUsage.Index)
            },
        ),
        info,
    ).also { buffer.gpuBuffer = it }

/**
 * Writes [buffer]'s upload data into the start of [gpu], its GPU buffer, where it has any, and lets it go: as many bytes
 * as the data holds up to its limit, which may be fewer than the buffer has, the rest written by a compute shader.
 */
internal fun GPUBackend.uploadPending(buffer: GpuBuffer, gpu: GpuBufferWgpu) {
    val upload = buffer.uploadData ?: return
    buffer.uploadData = null
    val bytes = minOf(upload.bytes, gpu.size)
    counted(bytes)
    upload.asArrayBuffer { arrayBuffer ->
        device.queue.writeBuffer(buffer = gpu.buffer, bufferOffset = 0uL, data = arrayBuffer, dataOffset = 0uL, size = bytes.toULong())
    }
}

/** The bytes a buffer holds up to its limit. */
private val Buffer.bytes: Long get() = limit.toLong() * when (this) {
    is Float32Buffer, is Int32Buffer -> Int.SIZE_BYTES
    is Uint16Buffer -> Short.SIZE_BYTES
    else -> 1
}
