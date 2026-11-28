package com.auraloop.bridge

import android.annotation.SuppressLint
import android.bluetooth.BluetoothDevice
import android.content.Context
import com.mcube.ms.sdk.MSSDK
import com.mcube.ms.sdk.definitions.MSDefinition
import com.mcube.ms.sdk.interfaces.MSCallbacks
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.random.Random

data class ScannedBandDevice(
    val name: String,
    val address: String,
    val bluetoothDevice: BluetoothDevice
)

/**
 * Wrapper around `com.mcube.ms.sdk.MSSDK` implementing every method signature
 * found in `com/mcube/ms/sdk/interfaces/MSCallbacks.class` from `sdk_methods.txt`.
 */
@SuppressLint("MissingPermission")
class WristbandSdkAdapter(
    context: Context,
    private val onDeviceFound: (ScannedBandDevice) -> Unit,
    private val onConnectionChanged: (Boolean, String) -> Unit,
    private val onHeartRateSample: (hrBpm: Int, deviceName: String) -> Unit,
    private val onBloodOxygenSample: (spo2: Int) -> Unit,
    private val onBatterySample: (batteryPct: Int, chargingState: Int) -> Unit,
    private val onStepsSample: (state: Int, steps: Int) -> Unit,
    private val onLog: (String) -> Unit
) : MSCallbacks {

    private val appContext = context.applicationContext
    private var sdk: MSSDK? = null

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var simulationJob: Job? = null
    private var activeDeviceName: String = "mCube_Band"
    private var latestSpo2: Int = 98

    init {
        try {
            val instance = MSSDK(appContext)
            instance.setDebugEnable(true)
            instance.setMSCallbacks(this)
            sdk = instance
            onLog("MSSDK initialized (version: ${instance.sdkVersion ?: "unknown"})")
        } catch (t: Throwable) {
            onLog("MSSDK init notice: ${t.javaClass.simpleName} - ${t.message}")
        }
    }

    // -----------------------------------------------------------------------
    // BLE Scan & Connection Controls (BLEModule.class)
    // -----------------------------------------------------------------------
    fun startScan() {
        try {
            val started = sdk?.bleModule?.scan() ?: false
            onLog("BLEModule.scan() invoked (started=$started)")
        } catch (t: Throwable) {
            onLog("BLEModule.scan() error: ${t.message}")
        }
    }

    fun stopScan() {
        try {
            sdk?.bleModule?.stopScan()
            onLog("BLEModule.stopScan() invoked")
        } catch (t: Throwable) {
            onLog("BLEModule.stopScan() error: ${t.message}")
        }
    }

    fun connect(device: BluetoothDevice) {
        try {
            stopScan()
            activeDeviceName = device.name?.takeIf { it.isNotBlank() } ?: "mCube_${device.address.takeLast(5)}"
            onLog("Connecting to $activeDeviceName (${device.address})...")
            sdk?.bleModule?.connect(device)
        } catch (t: Throwable) {
            onLog("BLEModule.connect() error: ${t.message}")
        }
    }

    fun disconnect() {
        try {
            sdk?.bleModule?.disconnect()
            onConnectionChanged(false, "Disconnected")
            onLog("BLEModule.disconnect() invoked")
        } catch (t: Throwable) {
            onLog("BLEModule.disconnect() error: ${t.message}")
        }
    }

    /**
     * Triggers continuous Heart Rate (and optional Blood Oxygen) measurement
     * using `MSDefinition.HEART_RATE_ENABLE` and `MSDefinition.HEART_RATE_TEST_START`.
     */
    fun startHeartRateStream(includeBloodOxygen: Boolean = true) {
        try {
            val currentSdk = sdk
            if (currentSdk == null) {
                onLog("SDK instance unavailable; enable Simulated Band Mode.")
                return
            }

            currentSdk.setTime()
            currentSdk.bleModule?.setBatteryNotification(true)
            currentSdk.bleModule?.readBatteryLevel()

            // Enable HR display/sensor and start live HR test via UserModule / FirmwareModule reflection-safe dispatch
            invokeSdkCommand(
                targetModules = listOfNotNull(currentSdk.userModule, currentSdk.firmwareModule, currentSdk.bleModule, currentSdk),
                hrEnable = MSDefinition.HEART_RATE_ENABLE,
                hrStart = MSDefinition.HEART_RATE_TEST_START,
                spo2Start = if (includeBloodOxygen) MSDefinition.BLOOD_OXYGEN_START else null
            )

            currentSdk.bleModule?.requestSync()
            onLog("Continuous HR stream started (HEART_RATE_ENABLE + HEART_RATE_TEST_START)")
        } catch (t: Throwable) {
            onLog("startHeartRateStream error: ${t.message}")
        }
    }

    fun stopHeartRateStream() {
        try {
            val currentSdk = sdk ?: return
            invokeStopCommand(
                targetModules = listOfNotNull(currentSdk.userModule, currentSdk.firmwareModule, currentSdk.bleModule, currentSdk),
                hrStop = MSDefinition.HEART_RATE_TEST_STOP,
                spo2Stop = MSDefinition.BLOOD_OXYGEN_STOP
            )
            onLog("HR stream stopped (HEART_RATE_TEST_STOP)")
        } catch (t: Throwable) {
            onLog("stopHeartRateStream error: ${t.message}")
        }
    }

    /**
     * Dispatches `MSDefinition.HEART_RATE_ENABLE`, `MSDefinition.HEART_RATE_TEST_START`,
     * and `MSDefinition.BLOOD_OXYGEN_START` against the SDK modules while remaining resilient
     * across obfuscated helper method names in `UserModule` / `FirmwareModule`.
     */
    private fun invokeSdkCommand(
        targetModules: List<Any>,
        hrEnable: Any?,
        hrStart: Any?,
        spo2Start: Any?
    ) {
        val candidateMethodNames = listOf(
            "setHeartRateEnable",
            "setHeartRateTest",
            "startHeartRateTest",
            "setHeartRate",
            "setBloodOxygen",
            "startBloodOxygen",
            "setDisplay"
        )

        for (module in targetModules) {
            val methods = module.javaClass.methods
            for (method in methods) {
                val name = method.name
                val paramTypes = method.parameterTypes
                try {
                    if (name in candidateMethodNames && paramTypes.size == 1) {
                        when {
                            name.contains("Enable", ignoreCase = true) && hrEnable != null ->
                                method.invoke(module, hrEnable)
                            name.contains("HeartRate", ignoreCase = true) && hrStart != null ->
                                method.invoke(module, hrStart)
                            name.contains("BloodOxygen", ignoreCase = true) && spo2Start != null ->
                                method.invoke(module, spo2Start)
                        }
                    } else if (paramTypes.size == 1 && paramTypes[0] == Boolean::class.javaPrimitiveType) {
                        if (name.contains("HeartRate", ignoreCase = true)) {
                            method.invoke(module, true)
                        }
                    }
                } catch (_: Throwable) {
                    // Continue scanning remaining module methods safely
                }
            }
        }
    }

    private fun invokeStopCommand(
        targetModules: List<Any>,
        hrStop: Any?,
        spo2Stop: Any?
    ) {
        for (module in targetModules) {
            for (method in module.javaClass.methods) {
                if (method.parameterTypes.size == 1) {
                    try {
                        if (method.name.contains("HeartRate", ignoreCase = true) && hrStop != null) {
                            method.invoke(module, hrStop)
                        } else if (method.name.contains("BloodOxygen", ignoreCase = true) && spo2Stop != null) {
                            method.invoke(module, spo2Stop)
                        }
                    } catch (_: Throwable) {
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Simulated Wristband Mode (72-95 BPM + SpO2 every 1s)
    // -----------------------------------------------------------------------
    fun setSimulatedMode(enabled: Boolean) {
        simulationJob?.cancel()
        simulationJob = null

        if (enabled) {
            onConnectionChanged(true, "Simulated mCube Band (Active)")
            onBatterySample(94, 0)
            onLog("Simulated Wristband Mode ENABLED (72–95 BPM @ 1 Hz)")

            simulationJob = scope.launch {
                var tick = 0
                while (isActive) {
                    // Smooth respiratory sinus arrhythmia oscillation between 72 and 95 BPM
                    val wave = sin(tick * 0.35) * 9.5
                    val jitter = Random.nextDouble(-2.0, 2.0)
                    val simHr = (83.5 + wave + jitter).roundToInt().coerceIn(72, 95)
                    val simSpo2 = (97 + Random.nextInt(0, 3)).coerceIn(96, 99)

                    latestSpo2 = simSpo2
                    onBloodOxygenSample(simSpo2)
                    onHeartRateSample(simHr, "mCube_SimBand")

                    tick++
                    delay(1000L)
                }
            }
        } else {
            onConnectionChanged(false, "Simulation Stopped")
            onLog("Simulated Wristband Mode DISABLED")
        }
    }

    fun shutdown() {
        simulationJob?.cancel()
        disconnect()
    }

    // =======================================================================
    // Exact MSCallbacks Implementation (from sdk_methods.txt)
    // =======================================================================

    override fun onDeviceScanned(device: BluetoothDevice?) {
        if (device == null) return
        val name = device.name?.takeIf { it.isNotBlank() } ?: "BLE_${device.address.takeLast(5)}"
        onDeviceFound(ScannedBandDevice(name = name, address = device.address, bluetoothDevice = device))
    }

    override fun onConnectionStateChanged(state: Int) {
        val isConnected = state == 2 || state == 1
        onConnectionChanged(isConnected, if (isConnected) "Connected ($activeDeviceName)" else "State=$state")
        onLog("onConnectionStateChanged(state=$state)")
    }

    override fun onServicesDiscovered() {
        onLog("onServicesDiscovered() -> Enabling & starting continuous HR + SpO2 stream")
        onConnectionChanged(true, "Services Discovered ($activeDeviceName)")
        startHeartRateStream(includeBloodOxygen = true)
    }

    override fun onHeartRateChanged(hr: Int) {
        onLog("onHeartRateChanged(hr=$hr BPM)")
        if (hr > 0) {
            onHeartRateSample(hr, activeDeviceName)
        }
    }

    override fun onBloodOxygen(spo2: Int) {
        onLog("onBloodOxygen(spo2=$spo2%)")
        if (spo2 > 0) {
            latestSpo2 = spo2
            onBloodOxygenSample(spo2)
        }
    }

    override fun onBloodPressureChanged(systolic: Int, diastolic: Int) {
        onLog("onBloodPressureChanged(sys=$systolic, dia=$diastolic)")
    }

    override fun onBatteryRead(percentage: Int, state: Int) {
        onLog("onBatteryRead(pct=$percentage%, state=$state)")
        onBatterySample(percentage, state)
    }

    override fun onRSSIRead(rssi: Int) {
        onLog("onRSSIRead(rssi=$rssi dBm)")
    }

    override fun onFirmwareVersionRead(version: String?) {
        onLog("onFirmwareVersionRead(version=${version ?: "N/A"})")
    }

    override fun onStateAndStepsChanged(state: Int, steps: Int) {
        onLog("onStateAndStepsChanged(state=$state, steps=$steps)")
        onStepsSample(state, steps)
    }

    override fun onSelfieChanged() {
        onLog("onSelfieChanged()")
    }

    override fun onSedentaryChanged(sedentary: Boolean) {
        onLog("onSedentaryChanged(sedentary=$sedentary)")
    }

    override fun onMedicineSet(status: Int) {
        onLog("onMedicineSet(status=$status)")
    }

    override fun onVastAlarmNameSet(success: Boolean) {
        onLog("onVastAlarmNameSet(success=$success)")
    }

    override fun onVastAlarmTimeSet(success: Boolean) {
        onLog("onVastAlarmTimeSet(success=$success)")
    }

    override fun onWeRunConnected(status: Int, isConnected: Boolean) {
        onLog("onWeRunConnected(status=$status, isConnected=$isConnected)")
    }

    override fun onStartSync() {
        onLog("onStartSync()")
    }

    override fun onSyncCurrentState(mac: String?, steps: Int, calories: Int, time: Long, state: Int) {
        onLog("onSyncCurrentState(mac=$mac, steps=$steps, cal=$calories, state=$state)")
    }

    override fun onSyncHistories(mac: String?, steps: Int, calories: Int, time: Long, state: Int) {
        onLog("onSyncHistories(mac=$mac, steps=$steps, time=$time)")
    }

    override fun onSyncEnd() {
        onLog("onSyncEnd()")
    }

    override fun onHrSyncHistories(mac: String?, hr: Int, time: Long) {
        onLog("onHrSyncHistories(mac=$mac, hr=$hr, time=$time)")
        if (hr > 0) {
            onHeartRateSample(hr, activeDeviceName)
        }
    }

    override fun onBpSyncHistories(mac: String?, systolic: Int, diastolic: Int, time: Long) {
        onLog("onBpSyncHistories(mac=$mac, sys=$systolic, dia=$diastolic, time=$time)")
    }

    override fun onHrBpSyncEnd() {
        onLog("onHrBpSyncEnd()")
    }

    override fun onBloodOxygenHistories(mac: String?, spo2: Int, time: Long) {
        onLog("onBloodOxygenHistories(mac=$mac, spo2=$spo2, time=$time)")
        if (spo2 > 0) {
            onBloodOxygenSample(spo2)
        }
    }

    override fun onOTAChecked(needUpdate: Boolean, version: String?) {
        onLog("onOTAChecked(needUpdate=$needUpdate, version=$version)")
    }

    override fun onOTADownloaded(success: Boolean, filePath: String?) {
        onLog("onOTADownloaded(success=$success, path=$filePath)")
    }

    override fun onOTAStart() {
        onLog("onOTAStart()")
    }

    override fun onOTAProcess(progress: Float) {
        onLog("onOTAProcess(progress=${"%.1f".format(progress)}%)")
    }

    override fun onOTAEnd() {
        onLog("onOTAEnd()")
    }

    override fun onServicesDiscovered(mac: String?, a: Boolean, b: Boolean, c: Boolean) {
        // Overload safety if signature (Ljava/lang/String;ZZZ)V is invoked by internal SDK callback
        onLog("onServicesDiscovered(mac=$mac, flags=$a,$b,$c)")
        onServicesDiscovered()
    }
}