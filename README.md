# Voice-Controlled Car System with Bluetooth

An AI-powered voice command recognition system that controls a car via Bluetooth. The system listens to real-time voice commands, classifies them using a deep learning model (LSTM), and sends control signals to an Arduino.

## About the Project

This project combines speech recognition and embedded systems. A trained LSTM model detects Turkish voice commands and transmits corresponding control letters to an Arduino via Bluetooth serial communication.

## Technologies Used

- **Python** — core language
- **TensorFlow / Keras** — LSTM deep learning model
- **Librosa** — audio feature extraction (MFCC)
- **SoundDevice** — real-time audio recording
- **PySerial** — Bluetooth serial communication
- **Scikit-learn** — data preprocessing & evaluation
- **Arduino** — motor control hardware

## Supported Voice Commands

| Command | Sent to Arduino |
|---------|----------------|
| dur | S (Stop) |
| ileri git | F (Forward) |
| geri git | B (Backward) |
| saga don | T (Turn Right) |
| sola don | L (Turn Left) |

## Model Architecture

- LSTM (256 units)
- Batch Normalization + Dropout layers
- Dense layers (128 -> 64 -> 5)
- Input: 40 MFCC features extracted from 3-second audio clips
- Output: Softmax over 5 command classes

## Features

- Real-time voice command detection
- 3 operating modes: Manual, Continuous Listening, Direct Command
- Automatic Bluetooth reconnection on failure
- Confidence threshold (70%) to filter uncertain predictions
- Data augmentation during training for better accuracy

## Project Structure
```
├── main.py                    # Main application
├── voice_command_model.keras  # Trained model (auto-generated)
└── audio_data/
    ├── dur/
    ├── ileri git/
    ├── geri git/
    ├── saga don/
    └── sola don/
```

## How to Run

### 1. Install dependencies
```bash
pip install tensorflow librosa sounddevice pyserial scikit-learn matplotlib seaborn
```

### 2. Prepare audio data
Create folders for each command under your audio directory and fill them with `.wav` files (3 seconds, 16kHz recommended).

### 3. Run the application
```bash
python main.py
```

### 4. Select mode
- **Mode 1** — Manual: press Enter before each command
- **Mode 2** — Continuous: system listens automatically in a loop
- **Mode 3** — Direct: send commands without voice (for testing)

## Hardware Requirements

- Arduino (any model with serial support)
- Bluetooth module (HC-05 or similar)
- DC motors + motor driver
- Microphone
