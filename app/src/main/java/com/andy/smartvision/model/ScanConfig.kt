package com.andy.smartvision.model

enum class ScanPreset { TRAFFIC, SECURITY, FULL_AI, CUSTOM }
enum class ScanMode { FAST_SCAN, FULL_RENDER }

data class ScanConfig(
    val detectFaces: Boolean = true,
    val classifyAgeGender: Boolean = false,
    val detectVehiclesAndPets: Boolean = true,
    val detectPlatesAndOcr: Boolean = true,
    val detectBrandAndColor: Boolean = true,
    val useVirtualLine: Boolean = false,
    val showWatermark: Boolean = true,
    val showGps: Boolean = false,
    val scanMode: ScanMode = ScanMode.FULL_RENDER,
    val preset: ScanPreset = ScanPreset.FULL_AI,
    val maxVideoSeconds: Int = 90
) {
    companion object {
        fun fromPreset(preset: ScanPreset): ScanConfig = when (preset) {
            ScanPreset.TRAFFIC -> ScanConfig(
                detectFaces = false,
                classifyAgeGender = false,
                detectVehiclesAndPets = true,
                detectPlatesAndOcr = true,
                detectBrandAndColor = true,
                useVirtualLine = false
            )
            ScanPreset.SECURITY -> ScanConfig(
                detectFaces = true,
                classifyAgeGender = true,
                detectVehiclesAndPets = false,
                detectPlatesAndOcr = false,
                detectBrandAndColor = false,
                useVirtualLine = false
            )
            else -> ScanConfig()
        }
    }
}
