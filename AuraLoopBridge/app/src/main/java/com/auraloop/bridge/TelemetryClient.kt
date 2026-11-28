package com.auraloop.bridge

import com.google.gson.Gson
import com.google.gson.annotations.SerializedName
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.sin

data class IngestPayload(
    @SerializedName("device_name") val deviceName: String,
    @SerializedName("sampling_rate_hz") val samplingRateHz: Int = 1,
    @SerializedName("ppg_raw") val ppgRaw: List<Float>,
    @SerializedName("rr_ms") val rrMs: List<Float>,
    @SerializedName("hr_bpm") val hrBpm: Float,
    @SerializedName("spo2") val spo2: Int
)

class TelemetryClient(
    private val onStatusUpdate: (String) -> Unit
) {
    private val gson = Gson()
    private val jsonMediaType = "application/json; charset=utf-8".toMediaType()

    private val httpClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(3, TimeUnit.SECONDS)
        .writeTimeout(3, TimeUnit.SECONDS)
        .readTimeout(3, TimeUnit.SECONDS)
        .build()

    // Rolling buffers so each POST carries recent beat-to-beat context
    private val recentRrBuffer = ArrayDeque<Float>(20)
    private var phaseRad = 0.0

    @Synchronized
    private fun updateRollingSignals(rrMs: Float): Pair<List<Float>, List<Float>> {
        if (recentRrBuffer.size >= 15) {
            recentRrBuffer.removeFirst()
        }
        recentRrBuffer.addLast(rrMs)

        // Synthesize a pulse wave sample synchronized with current RR interval
        val freqHz = 1000.0 / rrMs.coerceIn(350f, 1800f)
        val ppgWave = List(10) { idx ->
            val t = phaseRad + (2.0 * PI * freqHz * (idx / 10.0))
            (0.65 * sin(t) + 0.25 * sin(2.0 * t + 0.4)).toFloat()
        }
        phaseRad = (phaseRad + 2.0 * PI * freqHz) % (2.0 * PI)

        return Pair(ppgWave, recentRrBuffer.toList())
    }

    /**
     * Derives instantaneous RR interval (`rrMs = if (hr > 0) 60000f / hr else 800f`)
     * and dispatches an asynchronous HTTP POST to `http://<SERVER_IP>:<PORT>/ingest`.
     */
    fun postTelemetry(
        serverIp: String,
        serverPort: String,
        deviceName: String,
        hrBpm: Int,
        spo2: Int
    ): Float {
        val cleanIp = serverIp.trim().ifEmpty { "192.168.1.10" }
        val cleanPort = serverPort.trim().ifEmpty { "8000" }
        val rrMs = if (hrBpm > 0) 60000f / hrBpm.toFloat() else 800f

        val (ppgRaw, rrList) = updateRollingSignals(rrMs)

        val payload = IngestPayload(
            deviceName = deviceName,
            samplingRateHz = 1,
            ppgRaw = ppgRaw,
            rrMs = rrList,
            hrBpm = hrBpm.toFloat(),
            spo2 = spo2
        )

        val url = "http://$cleanIp:$cleanPort/ingest"
        val bodyJson = gson.toJson(payload)
        val request = try {
            Request.Builder()
                .url(url)
                .post(bodyJson.toRequestBody(jsonMediaType))
                .build()
        } catch (e: IllegalArgumentException) {
            onStatusUpdate("Invalid URL ($url): ${e.message}")
            return rrMs
        }

        httpClient.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                onStatusUpdate("ERR: ${e.localizedMessage ?: "Unreachable ($cleanIp:$cleanPort)"}")
            }

            override fun onResponse(call: Call, response: Response) {
                response.use { resp ->
                    if (resp.isSuccessful) {
                        onStatusUpdate("200 OK (HR=$hrBpm BPM, RR=${"%.1f".format(rrMs)} ms)")
                    } else {
                        onStatusUpdate("HTTP ${resp.code}: ${resp.message}")
                    }
                }
            }
        })

        return rrMs
    }
}
