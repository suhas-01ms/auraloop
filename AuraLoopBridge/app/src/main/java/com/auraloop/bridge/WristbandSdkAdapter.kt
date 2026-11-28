package com.auraloop.bridge
import android.bluetooth.BluetoothDevice
import android.content.Context
import android.os.Handler
import android.os.Looper
import com.mcube.ms.sdk.MSSDK
import com.mcube.ms.sdk.interfaces.MSCallbacks
import kotlin.random.Random

class WristbandSdkAdapter(context: Context, private val onDeviceFound: (BluetoothDevice) -> Unit, private val onStatus: (String) -> Unit, private val onBiometrics: (Int, Int, Int) -> Unit) {
    private val sdk = MSSDK(context)
    private val handler = Handler(Looper.getMainLooper())
    private var simRunning = false
    private var lastHr = 76; private var lastSpo2 = 98; private var lastBattery = 100

    init {
        sdk.setMSCallbacks(object : MSCallbacks {
            override fun onDeviceScanned(device: BluetoothDevice?) { device?.let { onDeviceFound(it) } }
            override fun onConnectionStateChanged(state: Int) { onStatus("BLE State: $state") }
            override fun onServicesDiscovered() { onStatus("Services Discovered - Ready") }
            override fun onHeartRateChanged(hr: Int) { lastHr = hr; onBiometrics(lastHr, lastSpo2, lastBattery) }
            override fun onBloodOxygen(spo2: Int) { lastSpo2 = spo2; onBiometrics(lastHr, lastSpo2, lastBattery) }
            override fun onBatteryRead(level: Int) { lastBattery = level; onBiometrics(lastHr, lastSpo2, lastBattery) }
            override fun onBloodPressureChanged(p0: Int, p1: Int) {}
            override fun onStateAndStepsChanged(p0: Int, p1: Int) {}
            override fun onRSSIRead(p0: Int) {}
            override fun onFirmwareVersionRead(p0: String?) {}
            override fun onStartSync() {}
            override fun onSyncCurrentState(p0: Int, p1: Int) {}
            override fun onSyncHistories(p0: String?, p1: Int, p2: Int, p3: Long) {}
            override fun onSyncEnd() {}
            override fun onHrSyncHistories(p0: String?, p1: Int, p2: Long) {}
            override fun onBpSyncHistories(p0: String?, p1: Int, p2: Int, p3: Long) {}
            override fun onBloodOxygenHistories(p0: String?, p1: Int, p2: Long) {}
            override fun onHrBpSyncEnd() {}
            override fun onSedentaryChanged(p0: Boolean) {}
            override fun onSelfieChanged(p0: Boolean) {}
            override fun onMedicineSet(p0: Boolean) {}
            override fun onVastAlarmNameSet(p0: Boolean) {}
            override fun onVastAlarmTimeSet(p0: Boolean) {}
            override fun onOTAChecked(p0: Boolean, p1: String?) {}
            override fun onOTADownloaded(p0: Boolean, p1: String?) {}
            override fun onOTAStart() {}
            override fun onOTAProcess(p0: Float) {}
            override fun onOTAEnd(p0: Boolean) {}
            override fun onWeRunConnected(p0: Boolean) {}
        })
    }
    fun startScan() { onStatus("Scanning..."); sdk.bleModule.scan() }
    fun stopScan() { sdk.bleModule.stopScan(); onStatus("Scan stopped") }
    fun connect(device: BluetoothDevice) { onStatus("Connecting to ${device.address}..."); sdk.bleModule.connect(device) }
    fun disconnect() { sdk.bleModule.disconnect(); onStatus("Disconnected") }
    fun setSimulationMode(enabled: Boolean) {
        simRunning = enabled; handler.removeCallbacksAndMessages(null)
        if (enabled) {
            onStatus("Simulated Mode Active")
            handler.post(object : Runnable { override fun run() { if (!simRunning) return; lastHr = Random.nextInt(72, 96); lastSpo2 = Random.nextInt(96, 100); onBiometrics(lastHr, lastSpo2, lastBattery); handler.postDelayed(this, 1000) } })
        } else onStatus("Simulation Stopped")
    }
}
