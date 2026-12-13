package com.liftlens.app.vision

import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLUtils
import android.opengl.Matrix
import android.os.Handler
import android.os.HandlerThread
import android.view.Surface
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Lightweight EGL14 + GLES20 helper for:
 * 1) Hardware-decoding video frames via SurfaceTexture (OES external texture) with exact rotation.
 * 2) Reading upright downscaled Bitmaps for offline ML Kit Pose inference.
 * 3) Compositing an Android Canvas overlay Bitmap onto video frames and encoding directly
 *    to a MediaCodec input Surface with exact presentation timestamps.
 */
internal class GlEglContext private constructor(
    val display: EGLDisplay,
    val context: EGLContext,
    val surface: EGLSurface
) {
    fun makeCurrent() {
        check(EGL14.eglMakeCurrent(display, surface, surface, context)) {
            "eglMakeCurrent failed: 0x${Integer.toHexString(EGL14.eglGetError())}"
        }
    }

    fun setPresentationTimeNs(timeNs: Long) {
        EGLExt.eglPresentationTimeANDROID(display, surface, timeNs)
    }

    fun swapBuffers(): Boolean = EGL14.eglSwapBuffers(display, surface)

    fun release() {
        if (display !== EGL14.EGL_NO_DISPLAY) {
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            EGL14.eglDestroySurface(display, surface)
            EGL14.eglDestroyContext(display, context)
            EGL14.eglReleaseThread()
            EGL14.eglTerminate(display)
        }
    }

    companion object {
        private const val EGL_RECORDABLE_ANDROID = 0x3142

        fun createWindowSurface(windowSurface: Surface): GlEglContext {
            val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            check(display !== EGL14.EGL_NO_DISPLAY) { "Unable to get EGL14 display" }
            val version = IntArray(2)
            check(EGL14.eglInitialize(display, version, 0, version, 1)) { "Unable to initialize EGL14" }

            val attribs = intArrayOf(
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL_RECORDABLE_ANDROID, 1,
                EGL14.EGL_NONE
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val numConfigs = IntArray(1)
            check(EGL14.eglChooseConfig(display, attribs, 0, configs, 0, 1, numConfigs, 0) && numConfigs[0] > 0) {
                "Unable to find recordable EGLConfig"
            }

            val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE)
            val context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
            check(context !== EGL14.EGL_NO_CONTEXT) { "Failed to create EGLContext" }

            val surfaceAttribs = intArrayOf(EGL14.EGL_NONE)
            val eglSurface = EGL14.eglCreateWindowSurface(display, configs[0], windowSurface, surfaceAttribs, 0)
            check(eglSurface !== EGL14.EGL_NO_SURFACE) { "Failed to create EGLWindowSurface" }

            return GlEglContext(display, context, eglSurface)
        }

        fun createPbufferSurface(width: Int, height: Int): GlEglContext {
            val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            check(display !== EGL14.EGL_NO_DISPLAY) { "Unable to get EGL14 display" }
            val version = IntArray(2)
            check(EGL14.eglInitialize(display, version, 0, version, 1)) { "Unable to initialize EGL14" }

            val attribs = intArrayOf(
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_NONE
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val numConfigs = IntArray(1)
            check(EGL14.eglChooseConfig(display, attribs, 0, configs, 0, 1, numConfigs, 0) && numConfigs[0] > 0) {
                "Unable to find pbuffer EGLConfig"
            }

            val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE)
            val context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
            check(context !== EGL14.EGL_NO_CONTEXT) { "Failed to create EGLContext" }

            val pbufferAttribs = intArrayOf(
                EGL14.EGL_WIDTH, width,
                EGL14.EGL_HEIGHT, height,
                EGL14.EGL_NONE
            )
            val eglSurface = EGL14.eglCreatePbufferSurface(display, configs[0], pbufferAttribs, 0)
            check(eglSurface !== EGL14.EGL_NO_SURFACE) { "Failed to create EGLPbufferSurface" }

            return GlEglContext(display, context, eglSurface)
        }
    }
}

/**
 * Manages a SurfaceTexture + Surface + dedicated HandlerThread so MediaCodec decoder outputs
 * can be synchronized safely on a background worker thread without blocking the Main Looper.
 */
internal class GlDecoderOutputSurface : SurfaceTexture.OnFrameAvailableListener {
    val textureId: Int
    val surfaceTexture: SurfaceTexture
    val surface: Surface

    private val handlerThread = HandlerThread("LiftLensGlFrameWaiter").apply { start() }
    private val frameSyncLock = Object()
    @Volatile
    private var frameAvailable = false

    init {
        val textures = IntArray(1)
        GLES20.glGenTextures(1, textures, 0)
        textureId = textures[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureId)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

        surfaceTexture = SurfaceTexture(textureId)
        surfaceTexture.setOnFrameAvailableListener(this, Handler(handlerThread.looper))
        surface = Surface(surfaceTexture)
    }

    override fun onFrameAvailable(st: SurfaceTexture?) {
        synchronized(frameSyncLock) {
            frameAvailable = true
            frameSyncLock.notifyAll()
        }
    }

    fun awaitNewImage(timeoutMs: Long = 2500L): Boolean {
        val deadline = System.currentTimeMillis() + timeoutMs
        synchronized(frameSyncLock) {
            while (!frameAvailable) {
                val remaining = deadline - System.currentTimeMillis()
                if (remaining <= 0L) return false
                frameSyncLock.wait(remaining)
            }
            frameAvailable = false
        }
        surfaceTexture.updateTexImage()
        return true
    }

    fun getTransformMatrix(matrix: FloatArray) {
        surfaceTexture.getTransformMatrix(matrix)
    }

    fun release() {
        surface.release()
        surfaceTexture.release()
        handlerThread.quitSafely()
        GLES20.glDeleteTextures(1, intArrayOf(textureId), 0)
    }
}

/**
 * Draws an OES video texture (with arbitrary rotation and optional Y-flip for glReadPixels)
 * and optionally alpha-composites a 2D Android Canvas overlay Bitmap on top.
 */
internal class GlQuadCompositor {

    private val oesProgram: Int
    private val oesMvpLoc: Int
    private val oesStLoc: Int
    private val oesPosLoc: Int
    private val oesTexLoc: Int

    private val overlayProgram: Int
    private val overlayPosLoc: Int
    private val overlayTexLoc: Int
    private val overlayTextureId: Int

    private val videoQuadBuffer: FloatBuffer
    private val overlayQuadBuffer: FloatBuffer
    private val mvpMatrix = FloatArray(16)
    private var overlayAllocated = false

    init {
        oesProgram = createProgram(VERTEX_SHADER_OES, FRAGMENT_SHADER_OES)
        oesMvpLoc = GLES20.glGetUniformLocation(oesProgram, "uMVPMatrix")
        oesStLoc = GLES20.glGetUniformLocation(oesProgram, "uSTMatrix")
        oesPosLoc = GLES20.glGetAttribLocation(oesProgram, "aPosition")
        oesTexLoc = GLES20.glGetAttribLocation(oesProgram, "aTexCoord")

        overlayProgram = createProgram(VERTEX_SHADER_2D, FRAGMENT_SHADER_2D)
        overlayPosLoc = GLES20.glGetAttribLocation(overlayProgram, "aPosition")
        overlayTexLoc = GLES20.glGetAttribLocation(overlayProgram, "aTexCoord")

        val tex = IntArray(1)
        GLES20.glGenTextures(1, tex, 0)
        overlayTextureId = tex[0]
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, overlayTextureId)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

        // Triangle strip: (x, y, u, v) - standard GL bottom-up UVs for SurfaceTexture
        videoQuadBuffer = floatBufferOf(
            -1f, -1f, 0f, 0f,
             1f, -1f, 1f, 0f,
            -1f,  1f, 0f, 1f,
             1f,  1f, 1f, 1f
        )

        // Triangle strip for Android Bitmap (top-down row 0 -> v=0)
        overlayQuadBuffer = floatBufferOf(
            -1f, -1f, 0f, 1f,
             1f, -1f, 1f, 1f,
            -1f,  1f, 0f, 0f,
             1f,  1f, 1f, 0f
        )
    }

    fun drawVideoFrame(
        oesTextureId: Int,
        stMatrix: FloatArray,
        rotationDegrees: Int,
        flipYForReadback: Boolean,
        viewportWidth: Int,
        viewportHeight: Int
    ) {
        GLES20.glViewport(0, 0, viewportWidth, viewportHeight)
        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)

        Matrix.setIdentityM(mvpMatrix, 0)
        if (flipYForReadback) {
            Matrix.scaleM(mvpMatrix, 0, 1f, -1f, 1f)
        }
        if (rotationDegrees != 0) {
            // Video rotationDegrees is clockwise; OpenGL rotation around +Z is counter-clockwise
            Matrix.rotateM(mvpMatrix, 0, -rotationDegrees.toFloat(), 0f, 0f, 1f)
        }

        GLES20.glUseProgram(oesProgram)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTextureId)

        GLES20.glUniformMatrix4fv(oesMvpLoc, 1, false, mvpMatrix, 0)
        GLES20.glUniformMatrix4fv(oesStLoc, 1, false, stMatrix, 0)

        videoQuadBuffer.position(0)
        GLES20.glEnableVertexAttribArray(oesPosLoc)
        GLES20.glVertexAttribPointer(oesPosLoc, 2, GLES20.GL_FLOAT, false, 16, videoQuadBuffer)

        videoQuadBuffer.position(2)
        GLES20.glEnableVertexAttribArray(oesTexLoc)
        GLES20.glVertexAttribPointer(oesTexLoc, 2, GLES20.GL_FLOAT, false, 16, videoQuadBuffer)

        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(oesPosLoc)
        GLES20.glDisableVertexAttribArray(oesTexLoc)
    }

    fun drawOverlayBitmap(overlayBitmap: Bitmap) {
        GLES20.glEnable(GLES20.GL_BLEND)
        // Android Bitmap ARGB_8888 stores premultiplied alpha
        GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ONE_MINUS_SRC_ALPHA)

        GLES20.glUseProgram(overlayProgram)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, overlayTextureId)

        if (!overlayAllocated) {
            GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, overlayBitmap, 0)
            overlayAllocated = true
        } else {
            GLUtils.texSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, overlayBitmap)
        }

        overlayQuadBuffer.position(0)
        GLES20.glEnableVertexAttribArray(overlayPosLoc)
        GLES20.glVertexAttribPointer(overlayPosLoc, 2, GLES20.GL_FLOAT, false, 16, overlayQuadBuffer)

        overlayQuadBuffer.position(2)
        GLES20.glEnableVertexAttribArray(overlayTexLoc)
        GLES20.glVertexAttribPointer(overlayTexLoc, 2, GLES20.GL_FLOAT, false, 16, overlayQuadBuffer)

        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(overlayPosLoc)
        GLES20.glDisableVertexAttribArray(overlayTexLoc)
        GLES20.glDisable(GLES20.GL_BLEND)
    }

    fun release() {
        GLES20.glDeleteProgram(oesProgram)
        GLES20.glDeleteProgram(overlayProgram)
        GLES20.glDeleteTextures(1, intArrayOf(overlayTextureId), 0)
    }

    private fun floatBufferOf(vararg values: Float): FloatBuffer {
        return ByteBuffer.allocateDirect(values.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .apply {
                put(values)
                position(0)
            }
    }

    private fun createProgram(vertexSource: String, fragmentSource: String): Int {
        val vShader = compileShader(GLES20.GL_VERTEX_SHADER, vertexSource)
        val fShader = compileShader(GLES20.GL_FRAGMENT_SHADER, fragmentSource)
        val program = GLES20.glCreateProgram()
        GLES20.glAttachShader(program, vShader)
        GLES20.glAttachShader(program, fShader)
        GLES20.glLinkProgram(program)
        val linkStatus = IntArray(1)
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, linkStatus, 0)
        check(linkStatus[0] == GLES20.GL_TRUE) {
            "GL program link failed: ${GLES20.glGetProgramInfoLog(program)}"
        }
        GLES20.glDeleteShader(vShader)
        GLES20.glDeleteShader(fShader)
        return program
    }

    private fun compileShader(type: Int, source: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, source)
        GLES20.glCompileShader(shader)
        val compiled = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, compiled, 0)
        check(compiled[0] == GLES20.GL_TRUE) {
            "GL shader compile failed: ${GLES20.glGetShaderInfoLog(shader)}"
        }
        return shader
    }

    companion object {
        private const val VERTEX_SHADER_OES = """
            uniform mat4 uMVPMatrix;
            uniform mat4 uSTMatrix;
            attribute vec4 aPosition;
            attribute vec4 aTexCoord;
            varying vec2 vTexCoord;
            void main() {
                gl_Position = uMVPMatrix * aPosition;
                vTexCoord = (uSTMatrix * aTexCoord).xy;
            }
        """

        private const val FRAGMENT_SHADER_OES = """
            #extension GL_OES_EGL_image_external : require
            precision mediump float;
            varying vec2 vTexCoord;
            uniform samplerExternalOES sTexture;
            void main() {
                gl_FragColor = texture2D(sTexture, vTexCoord);
            }
        """

        private const val VERTEX_SHADER_2D = """
            attribute vec4 aPosition;
            attribute vec4 aTexCoord;
            varying vec2 vTexCoord;
            void main() {
                gl_Position = aPosition;
                vTexCoord = aTexCoord.xy;
            }
        """

        private const val FRAGMENT_SHADER_2D = """
            precision mediump float;
            varying vec2 vTexCoord;
            uniform sampler2D sTexture;
            void main() {
                gl_FragColor = texture2D(sTexture, vTexCoord);
            }
        """
    }
}
