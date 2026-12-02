package de.fabmax.kool.pipeline.backend.webgpu

import de.fabmax.kool.pipeline.backend.GpuGeometry
import de.fabmax.kool.scene.Mesh
import de.fabmax.kool.scene.geometry.IndexedVertexList
import de.fabmax.kool.util.BaseReleasable
import de.fabmax.kool.util.checkIsNotReleased

class WgpuGeometry(val mesh: Mesh<*>, val vertexData: IndexedVertexList<*>, val backend: RenderBackendWebGpu) : BaseReleasable(), GpuGeometry {
    private val device: GPUDevice get() = backend.device

    // A list drawn from buffers the application fills ([IndexedVertexList.gpuSource]) makes none of its own.
    private val source = vertexData.gpuSource
    private val createdIndexBuffer: WgpuGrowingBuffer?
    private val createdVertexBuffer: WgpuGrowingBuffer?

    private val indexGpuBuffer: GpuBufferWgpu
        get() = createdIndexBuffer?.buffer ?: backend.gpuBufferOf(checkNotNull(source).indices, "${mesh.name} index data", null)
    private val vertexGpuBuffer: GpuBufferWgpu?
        get() = createdVertexBuffer?.buffer ?: source?.let { backend.gpuBufferOf(it.vertices, "${mesh.name} vertex data", null) }

    val indexBuffer: GPUBuffer get() = indexGpuBuffer.buffer
    val vertexBuffer: GPUBuffer? get() = vertexGpuBuffer?.buffer

    private var updateModCount = -1

    init {
        createdIndexBuffer = if (source != null) null else {
            WgpuGrowingBuffer(backend, "${mesh.name} index data", 4L * vertexData.numIndices, GPUBufferUsage.INDEX or GPUBufferUsage.COPY_DST)
        }
        createdVertexBuffer = if (source != null || vertexData.layout.structSize == 0) null else {
            WgpuGrowingBuffer(backend, "${mesh.name} vertex data", vertexData.layout.structSize * vertexData.numVertices.toLong())
        }
    }

    fun checkBuffers() {
        checkIsNotReleased()
        if (source != null) {
            backend.uploadPending(source.indices, indexGpuBuffer)
            vertexGpuBuffer?.let { backend.uploadPending(source.vertices, it) }
            return
        }
        if (vertexData.modCount.isDirty(updateModCount)) {
            updateModCount = vertexData.modCount.count
            createdIndexBuffer?.writeData(vertexData.indices)
            createdVertexBuffer?.writeData(vertexData.vertexData.buffer)
        }
    }

    override fun doRelease() {
        // The source's buffers are the application's, released by it.
        createdIndexBuffer?.release()
        createdVertexBuffer?.release()
    }
}
