package de.fabmax.kool.pipeline.backend.webgpu

import de.fabmax.kool.pipeline.GpuBuffer
import de.fabmax.kool.toJsNumber
import de.fabmax.kool.util.Float32BufferImpl
import de.fabmax.kool.util.Int32BufferImpl
import de.fabmax.kool.util.MixedBufferImpl
import de.fabmax.kool.util.Uint16BufferImpl
import de.fabmax.kool.util.Uint8BufferImpl
import kotlin.js.toJsNumber

/**
 * [buffer]'s GPU buffer, made where it is not yet with every use its usage names: bound as storage, drawn from as vertices,
 * instances or indices, or read as a draw's arguments. Whichever binds or draws it first makes it, so a buffer a compute
 * shader fills and a draw reads is one buffer.
 */
internal fun RenderBackendWebGpu.gpuBufferOf(buffer: GpuBuffer, label: String, info: String?): GpuBufferWgpu =
    buffer.gpuBuffer as GpuBufferWgpu? ?: createBuffer(
        GPUBufferDescriptor(
            label = label,
            size = (buffer.size * buffer.type.byteSize).toJsNumber(),
            usage = GPUBufferUsage.STORAGE or GPUBufferUsage.COPY_SRC or GPUBufferUsage.COPY_DST or
                (if (buffer.usage.isIndirect) GPUBufferUsage.INDIRECT else 0) or
                (if (buffer.usage.isVertex || buffer.usage.isInstance) GPUBufferUsage.VERTEX else 0) or
                (if (buffer.usage.isIndex) GPUBufferUsage.INDEX else 0),
        ),
        info,
    ).also { buffer.gpuBuffer = it }

/**
 * Writes [buffer]'s upload data into the start of [gpu], its GPU buffer, where it has any, and lets it go: as many
 * values as the data holds up to its limit, which may be fewer than the buffer has, the rest written by a compute shader.
 */
internal fun RenderBackendWebGpu.uploadPending(buffer: GpuBuffer, gpu: GpuBufferWgpu) {
    val upload = buffer.uploadData ?: return
    buffer.uploadData = null
    val (hostBuffer, valueBytes) = when (upload) {
        is Uint8BufferImpl -> upload.buffer to 1
        is Uint16BufferImpl -> upload.buffer to Short.SIZE_BYTES
        is Int32BufferImpl -> upload.buffer to Int.SIZE_BYTES
        is Float32BufferImpl -> upload.buffer to Int.SIZE_BYTES
        is MixedBufferImpl -> upload.buffer to 1
        else -> error("unexpected buffer type: ${upload::class.simpleName}")
    }
    // Sizes of a typed array's writes count its values, not its bytes.
    val values = minOf(upload.limit.toLong(), gpu.size / valueBytes)
    work.counted(values * valueBytes)
    device.queue.writeBuffer(
        buffer = gpu.buffer,
        bufferOffset = 0.toJsNumber(),
        data = hostBuffer,
        dataOffset = 0.toJsNumber(),
        size = values.toInt().toJsNumber(),
    )
}
