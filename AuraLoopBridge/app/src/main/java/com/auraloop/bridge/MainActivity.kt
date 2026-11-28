package com.auraloop.bridge

import android.Manifest
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : ComponentActivity() {

    // Server Configuration State
    private var serverIp by mutableStateOf("192.168.1.10")
    private var serverPort by mutableStateOf("8000")

    // BLE & Telemetry Live State
    private var connectionStatus by mutableStateOf("Disconnected")
    private var isConnected by mutableStateOf(false)
    private var simulatedMode by mutableStateOf(false)

    private var currentHrBpm by mutableIntStateOf(0)
    private var currentRrMs by mutableFloatStateOf(0f)
    private var currentSpo2 by mutableIntStateOf(98)
    private var currentBatteryPct by mutableIntStateOf(0)
    private var httpBridgeStatus by mutableStateOf("Idle (waiting for HR sample)")

    private val scannedDevices = mutableStateListOf<ScannedBandDevice>()
    private val debugLogs = mutableStateListOf<String>()

    private lateinit var telemetryClient: TelemetryClient
    private lateinit var sdkAdapter: WristbandSdkAdapter

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { grants ->
        val denied = grants.filterValues { !it }.keys
        if (denied.isEmpty()) {
            appendLog("All BLE & Location runtime permissions granted.")
        } else {
            appendLog("Permissions denied: ${denied.joinToString()}")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        telemetryClient = TelemetryClient { status ->
            runOnUiThread {
                httpBridgeStatus = status
            }
        }

        sdkAdapter = WristbandSdkAdapter(
            context = this,
            onDeviceFound = { device ->
                runOnUiThread {
                    if (scannedDevices.none { it.address == device.address }) {
                        scannedDevices.add(device)
                        appendLog("Scanned: ${device.name} [${device.address}]")
                    }
                }
            },
            onConnectionChanged = { connected, label ->
                runOnUiThread {
                    isConnected = connected
                    connectionStatus = label
                }
            },
            onHeartRateSample = { hr, deviceName ->
                val rr = telemetryClient.postTelemetry(
                    serverIp = serverIp,
                    serverPort = serverPort,
                    deviceName = deviceName,
                    hrBpm = hr,
                    spo2 = currentSpo2
                )
                runOnUiThread {
                    currentHrBpm = hr
                    currentRrMs = rr
                }
            },
            onBloodOxygenSample = { spo2 ->
                runOnUiThread {
                    currentSpo2 = spo2
                }
            },
            onBatterySample = { pct, _ ->
                runOnUiThread {
                    currentBatteryPct = pct
                }
            },
            onStepsSample = { _, steps ->
                appendLog("Steps update: $steps")
            },
            onLog = { msg ->
                appendLog(msg)
            }
        )

        requestBlePermissions()

        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    primary = Color(0xFF38BDF8),
                    secondary = Color(0xFFA855F7),
                    background = Color(0xFF0F172A),
                    surface = Color(0xFF1E293B)
                )
            ) {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    AuraLoopBridgeDashboard()
                }
            }
        }
    }

    private fun requestBlePermissions() {
        val permissions = mutableListOf(
            Manifest.permission.ACCESS_FINE_LOCATION,
            Manifest.permission.ACCESS_COARSE_LOCATION
        )
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            permissions.add(Manifest.permission.BLUETOOTH_SCAN)
            permissions.add(Manifest.permission.BLUETOOTH_CONNECT)
        }
        permissionLauncher.launch(permissions.toTypedArray())
    }

    private fun appendLog(message: String) {
        val time = SimpleDateFormat("HH:mm:ss", Locale.US).format(Date())
        val line = "[$time] $message"
        runOnUiThread {
            debugLogs.add(0, line)
            if (debugLogs.size > 120) {
                debugLogs.removeLast()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        sdkAdapter.shutdown()
    }

    @Composable
    private fun AuraLoopBridgeDashboard() {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // Header
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column {
                    Text(
                        text = "AuraLoop Bridge",
                        fontSize = 22.sp,
                        fontWeight = FontWeight.Bold,
                        color = Color.White
                    )
                    Text(
                        text = connectionStatus,
                        fontSize = 13.sp,
                        color = if (isConnected) Color(0xFF4ADE80) else Color(0xFFF87171)
                    )
                }

                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        text = "Simulated Band",
                        fontSize = 13.sp,
                        color = Color(0xFFCBD5E1),
                        modifier = Modifier.padding(end = 8.dp)
                    )
                    Switch(
                        checked = simulatedMode,
                        onCheckedChange = { enabled ->
                            simulatedMode = enabled
                            sdkAdapter.setSimulatedMode(enabled)
                        }
                    )
                }
            }

            // FastAPI Target Endpoint Input Row
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                OutlinedTextField(
                    value = serverIp,
                    onValueChange = { serverIp = it },
                    label = { Text("Laptop IP Address") },
                    singleLine = true,
                    modifier = Modifier.weight(0.68f)
                )
                OutlinedTextField(
                    value = serverPort,
                    onValueChange = { serverPort = it },
                    label = { Text("Port") },
                    singleLine = true,
                    modifier = Modifier.weight(0.32f)
                )
            }

            // Action Buttons: Scan Band | Start HR Stream | Disconnect
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Button(
                    onClick = {
                        scannedDevices.clear()
                        sdkAdapter.startScan()
                    },
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Scan Band")
                }

                Button(
                    onClick = { sdkAdapter.startHeartRateStream(includeBloodOxygen = true) },
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF10B981)),
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Start HR Stream", color = Color.Black, fontWeight = FontWeight.SemiBold)
                }

                OutlinedButton(
                    onClick = {
                        simulatedMode = false
                        sdkAdapter.setSimulatedMode(false)
                        sdkAdapter.disconnect()
                    },
                    modifier = Modifier.weight(0.85f)
                ) {
                    Text("Stop")
                }
            }

            // Live Telemetry Metric Cards (2x2 Grid)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                TelemetryMetricCard(
                    title = "Heart Rate",
                    value = if (currentHrBpm > 0) "$currentHrBpm BPM" else "-- BPM",
                    accent = Color(0xFFF43F5E),
                    modifier = Modifier.weight(1f)
                )
                TelemetryMetricCard(
                    title = "Derived RR Interval",
                    value = if (currentRrMs > 0f) "${"%.1f".format(currentRrMs)} ms" else "-- ms",
                    accent = Color(0xFF38BDF8),
                    modifier = Modifier.weight(1f)
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                TelemetryMetricCard(
                    title = "SpO2",
                    value = if (currentSpo2 > 0) "$currentSpo2 %" else "-- %",
                    accent = Color(0xFFA855F7),
                    modifier = Modifier.weight(1f)
                )
                TelemetryMetricCard(
                    title = "Battery",
                    value = if (currentBatteryPct > 0) "$currentBatteryPct %" else "-- %",
                    accent = Color(0xFF4ADE80),
                    modifier = Modifier.weight(1f)
                )
            }

            // HTTP Bridge Status Banner
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = Color(0xFF1E293B)),
                shape = RoundedCornerShape(10.dp)
            ) {
                Column(modifier = Modifier.padding(12.dp)) {
                    Text(
                        text = "HTTP Bridge -> POST http://$serverIp:$serverPort/ingest",
                        fontSize = 11.sp,
                        color = Color(0xFF94A3B8)
                    )
                    Spacer(modifier = Modifier.height(2.dp))
                    Text(
                        text = httpBridgeStatus,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = if (httpBridgeStatus.startsWith("200")) Color(0xFF4ADE80) else Color(0xFFFBBF24)
                    )
                }
            }

            // Scanned BLE Devices List
            if (scannedDevices.isNotEmpty()) {
                Text(
                    text = "Scanned BLE Wristbands (Tap to Connect)",
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = Color(0xFFCBD5E1)
                )
                LazyColumn(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(110.dp)
                        .background(Color(0xFF1E293B), RoundedCornerShape(8.dp))
                        .padding(6.dp)
                ) {
                    items(scannedDevices, key = { it.address }) { item ->
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable { sdkAdapter.connect(item.bluetoothDevice) }
                                .padding(vertical = 6.dp, horizontal = 8.dp),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(text = item.name, color = Color.White, fontWeight = FontWeight.Medium)
                            Text(text = item.address, color = Color(0xFF94A3B8), fontSize = 12.sp)
                        }
                        HorizontalDivider(color = Color(0xFF334155))
                    }
                }
            }

            // Scrollable Debug Log Console
            Text(
                text = "SDK & Telemetry Console",
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
                color = Color(0xFFCBD5E1)
            )
            LazyColumn(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .background(Color(0xFF090D16), RoundedCornerShape(8.dp))
                    .padding(10.dp)
            ) {
                items(debugLogs) { line ->
                    Text(
                        text = line,
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace,
                        color = Color(0xFF94A3B8),
                        modifier = Modifier.padding(vertical = 2.dp)
                    )
                }
            }
        }
    }

    @Composable
    private fun TelemetryMetricCard(
        title: String,
        value: String,
        accent: Color,
        modifier: Modifier = Modifier
    ) {
        Card(
            modifier = modifier,
            colors = CardDefaults.cardColors(containerColor = Color(0xFF1E293B)),
            shape = RoundedCornerShape(12.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                Text(text = title, fontSize = 12.sp, color = Color(0xFF94A3B8))
                Spacer(modifier = Modifier.height(4.dp))
                Text(
                    text = value,
                    fontSize = 20.sp,
                    fontWeight = FontWeight.Bold,
                    color = accent
                )
            }
        }
    }
}