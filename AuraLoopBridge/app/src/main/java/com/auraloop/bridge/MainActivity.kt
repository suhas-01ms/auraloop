package com.auraloop.bridge
import android.Manifest
import android.bluetooth.BluetoothDevice
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp

class MainActivity : ComponentActivity() {
    private val telemetryClient = TelemetryClient()
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val perms = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) arrayOf(Manifest.permission.BLUETOOTH_SCAN, Manifest.permission.BLUETOOTH_CONNECT, Manifest.permission.ACCESS_FINE_LOCATION) else arrayOf(Manifest.permission.ACCESS_FINE_LOCATION)
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {}.launch(perms)
        setContent {
            var serverIp by remember { mutableStateOf("192.168.1.10") }; var port by remember { mutableStateOf("8000") }
            var status by remember { mutableStateOf("Idle") }; var httpStatus by remember { mutableStateOf("Not Streaming") }
            var hr by remember { mutableStateOf(0) }; var spo2 by remember { mutableStateOf(0) }; var battery by remember { mutableStateOf(100) }
            var simMode by remember { mutableStateOf(false) }; val devices = remember { mutableStateListOf<BluetoothDevice>() }
            val adapter = remember {
                WristbandSdkAdapter(this, { d -> if (devices.none { it.address == d.address }) devices.add(d) }, { s -> status = s }) { h, s, b ->
                    hr = h; spo2 = s; battery = b
                    telemetryClient.sendTelemetry(serverIp, port, TelemetryPayload(if (simMode) "AuraLoop-Sim" else "mCube-Band", 1, emptyList(), listOf(if (h > 0) 60000f / h else 800f), h.toFloat(), s)) { httpStatus = it }
                }
            }
            MaterialTheme {
                Column(Modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text("AuraLoop Bridge", style = MaterialTheme.typography.headlineSmall)
                    Text("BLE: $status | HTTP: $httpStatus")
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedTextField(serverIp, { serverIp = it }, label = { Text("Laptop IP") }, modifier = Modifier.weight(2f))
                        OutlinedTextField(port, { port = it }, label = { Text("Port") }, modifier = Modifier.weight(1f))
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button({ adapter.startScan() }) { Text("Scan Band") }
                        Button({ adapter.stopScan() }) { Text("Stop") }
                        Switch(simMode, { simMode = it; adapter.setSimulationMode(it) })
                        Text("Sim")
                    }
                    Card(Modifier.fillMaxWidth()) { Column(Modifier.padding(16.dp)) { Text("HR: $hr BPM | RR: ${if (hr > 0) 60000 / hr else 0} ms"); Text("SpO2: $spo2% | Battery: $battery%") } }
                    devices.forEach { dev -> Button({ adapter.connect(dev) }, Modifier.fillMaxWidth()) { Text("Connect: ${dev.address}") } }
                }
            }
        }
    }
}
