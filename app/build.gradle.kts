plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.liftlens.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.liftlens.app"
        minSdk = 26
        targetSdk = 35
        versionCode = 12
        versionName = "2.3.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    signingConfigs {
        getByName("debug") {
            storeFile = file("debug.keystore")
            storePassword = "android"
            keyAlias = "androiddebugkey"
            keyPassword = "android"
        }
    }

    buildTypes {
        debug {
            signingConfig = signingConfigs.getByName("debug")
        }
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
    }

    splits {
        abi {
            isEnable = true
            reset()
            include("arm64-v8a")
            isUniversalApk = true
        }
    }

    packaging {
        jniLibs {
            // Required so Qualcomm Hexagon DSP FastRPC (ADSP_LIBRARY_PATH) can dlopen
            // libQnnHtp.so & libQnnHtpV79Skel.so directly from nativeLibraryDir on Android 12-16.
            useLegacyPackaging = true
        }
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

dependencies {
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.activity:activity-compose:1.9.3")

    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")

    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")

    // On-device ONNX Runtime with Qualcomm QNN Execution Provider (Hexagon HTP NPU + Adreno GPU
    // on Snapdragon devices like Galaxy S25 Ultra, with automatic XNNPACK CPU fallback elsewhere).
    // Models are NOT bundled in the APK — downloaded on demand for offline use.
    implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.24.3")

    // Smooth playback of input and annotated videos
    implementation("androidx.media3:media3-exoplayer:1.5.1")
    implementation("androidx.media3:media3-ui:1.5.1")

    testImplementation("junit:junit:4.13.2")
    debugImplementation("androidx.compose.ui:ui-tooling")
}

// Local desktop preview task: runs the exact production Kotlin PowerliftingAnalyzer on a trace JSON
tasks.register<JavaExec>("runLocalAnalysis") {
    dependsOn("compileDebugKotlin", "compileDebugUnitTestKotlin")
    mainClass.set("com.liftlens.app.tools.LocalAnalysisCli")
    classpath = files(
        layout.buildDirectory.dir("tmp/kotlin-classes/debug"),
        layout.buildDirectory.dir("tmp/kotlin-classes/debugUnitTest"),
        configurations.getByName("debugUnitTestRuntimeClasspath")
    )
    doFirst {
        val trace = project.findProperty("traceFile")?.toString()
            ?: error("Pass -PtraceFile=<path>")
        val out = project.findProperty("outFile")?.toString()
            ?: error("Pass -PoutFile=<path>")
        val lift = project.findProperty("lift")?.toString() ?: "AUTO"
        val lang = project.findProperty("lang")?.toString() ?: "EN"
        args = listOf(trace, out, lift, lang)
    }
}

tasks.register<JavaExec>("runBatchAnalysis") {
    dependsOn("compileDebugKotlin", "compileDebugUnitTestKotlin")
    mainClass.set("com.liftlens.app.tools.LocalAnalysisCli")
    classpath = files(
        layout.buildDirectory.dir("tmp/kotlin-classes/debug"),
        layout.buildDirectory.dir("tmp/kotlin-classes/debugUnitTest"),
        configurations.getByName("debugUnitTestRuntimeClasspath")
    )
    doFirst {
        val traceDir = project.findProperty("traceDir")?.toString()
            ?: error("Pass -PtraceDir=<dir>")
        val out = project.findProperty("outFile")?.toString()
            ?: error("Pass -PoutFile=<path>")
        val lift = project.findProperty("lift")?.toString() ?: "AUTO"
        val lang = project.findProperty("lang")?.toString() ?: "EN"
        args = listOf("--batch", traceDir, out, lift, lang)
    }
}
