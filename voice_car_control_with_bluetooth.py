import os
import numpy as np
import librosa
import pickle
import sounddevice as sd
import warnings
import serial
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten, LSTM, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

# Path to your audio files
ses_klasoru = r'C:\Users\Casper\OneDrive\Masaüstü\ilkproje'
komutlar = ["dur", "geri git", "ileri git", "saga dön", "sola dön"]

# Command mapping to letters for Arduino
komut_harfleri = {
    "dur": 'S',      # Stop
    "ileri git": 'F', # Forward (Right pedal)
    "geri git": 'B',  # Backward (Left pedal)
    "saga dön": 'T',  # Turn right (Forward)
    "sola dön": 'L'   # Turn left (Back)
}  

# Global Bluetooth connection
bt_connection = None

# Improved function to search for available COM ports
def list_available_com_ports():
    """List all available COM ports on the system."""
    available_ports = []
    for i in range(1, 21):  # Check COM1 to COM20
        port = f"COM{i}"
        try:
            ser = serial.Serial(port, 9600, timeout=0.5)
            ser.close()
            available_ports.append(port)
        except (OSError, serial.SerialException):
            pass
    return available_ports

# Initialize Bluetooth connection
def initialize_bluetooth(port):
    global bt_connection
    
    if bt_connection is not None:
        try:
            bt_connection.close()
        except:
            pass
        bt_connection = None
    
    try:
        bt_connection = serial.Serial(port, 9600, timeout=1)
        print(f"✅ Successfully connected to Bluetooth on {port}")
        time.sleep(1)  # Give time for connection to stabilize
        
        # Check if we can read anything (might be startup messages)
        if bt_connection.in_waiting:
            response = bt_connection.readline().decode('ascii', errors='ignore').strip()
            print(f"📩 Received from Arduino: {response}")
        
        return True
    except Exception as e:
        print(f"❌ Failed to connect to Bluetooth: {e}")
        print("⚠️ Available COM ports: " + ", ".join(list_available_com_ports() or ["None detected"]))
        return False

# Send command to Arduino via Bluetooth
def send_bluetooth_command(command, port='COM4'):
    global bt_connection
    
    arduino_cmd = komut_harfleri[command]
    print(f"📤 Sending command '{command}' ({arduino_cmd}) to Arduino")
    
    try:
        # Check if connection exists and is open
        if bt_connection is None or not bt_connection.is_open:
            if not initialize_bluetooth(port):
                print("⚠️ Could not establish Bluetooth connection. Command not sent.")
                return False
        
        # Clear any pending input
        bt_connection.reset_input_buffer()
        
        # Send the command
        bt_connection.write(arduino_cmd.encode())
        bt_connection.flush()  # Ensure data is sent immediately
        print(f"✓ Command sent: {arduino_cmd}")
        
        # Wait for acknowledgment
        time.sleep(0.2)
        if bt_connection.in_waiting:
            response = bt_connection.readline().decode('ascii', errors='ignore').strip()
            print(f"📩 Arduino responded: {response}")
        
        return True
            
    except Exception as e:
        print(f"❌ Error sending command: {e}")
        
        # Try to reinitialize the connection
        print("🔄 Attempting to reconnect...")
        if initialize_bluetooth(port):
            print("✅ Reconnected successfully")
            try:
                # Try sending the command again
                bt_connection.write(arduino_cmd.encode())
                bt_connection.flush()
                print(f"✓ Command resent after reconnection: {arduino_cmd}")
                return True
            except Exception as e2:
                print(f"❌ Failed to send command after reconnection: {e2}")
        
        return False

# One-hot encoding for commands
etiket_map = {
    "dur": [1, 0, 0, 0, 0],
    "geri git": [0, 0, 1, 0, 0],
    "ileri git": [0, 1, 0, 0, 0],
    "saga dön": [0, 0, 0, 1, 0],
    "sola dön": [0, 0, 0, 0, 1]
}

# Feature extraction function
def extract_features(file_path, sr=16000, duration=3.0):
    try:
        # Load audio file (only 3 seconds, sampling rate 16000)
        y, sr = librosa.load(file_path, sr=sr, duration=duration)
        
        # Normalize audio
        y = librosa.util.normalize(y)
        
        # If audio is too short, add padding
        if len(y) < int(duration * sr):
            y = np.pad(y, (0, int(duration * sr) - len(y)), 'constant')
        
        # If audio is too long, take only the first 3 seconds
        if len(y) > int(duration * sr):
            y = y[:int(duration * sr)]
        
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfccs_scaled = np.mean(mfccs, axis=1)  # Take mean along time axis
        
        return mfccs_scaled
    
    except Exception as e:
        print(f"Error: {file_path} could not be processed! -> {e}")
        return None

# Check if trained model exists, otherwise train a new one
def train_or_load_model():
    if os.path.exists("voice_command_model.keras"):
        print("Loading existing model...")
        return load_model("voice_command_model.keras")
    else:
        print("Training new model...")
        # Empty lists for features and labels
        X = []
        y = []

        # Check if the directory exists
        if not os.path.exists(ses_klasoru):
            print(f"Error: Directory {ses_klasoru} does not exist!")
            print("Please check the path to your audio files and update the 'ses_klasoru' variable.")
            print("Current directory is:", os.getcwd())
            # List available directories in the current location to help user find the correct path
            print("Available directories in current location:", [d for d in os.listdir() if os.path.isdir(d)])
            raise ValueError("Invalid audio directory path.")

        # Process audio files
        for etiket in komutlar:
            klasor_yolu = os.path.join(ses_klasoru, etiket)
            
            if os.path.isdir(klasor_yolu):
                dosyalar = [f for f in os.listdir(klasor_yolu) if f.endswith(".wav")]
                
                if not dosyalar:
                    print(f"Warning: No WAV files found in {klasor_yolu}")
                    continue
                    
                for dosya in dosyalar:
                    dosya_yolu = os.path.join(klasor_yolu, dosya)
                    
                    try:
                        # Extract features
                        features = extract_features(dosya_yolu)
                        
                        if features is not None:
                            # Add to lists
                            X.append(features)
                            y.append(etiket_map[etiket])
                            print(f"Processing: {dosya_yolu}")
                    except Exception as e:
                        print(f"Error: {dosya_yolu} could not be processed! -> {e}")
            else:
                print(f"Warning: Directory {klasor_yolu} not found!")

        # Check if any files were processed
        if len(X) == 0:
            print("\nTROUBLESHOOTING GUIDANCE:")
            print("1. Make sure you have created the following directory structure:")
            print(f"   {ses_klasoru}")
            print("   ├── dur")
            print("   ├── geri git")
            print("   ├── ileri git")
            print("   ├── saga dön")
            print("   └── sola dön")
            print("2. Each folder should contain .wav audio files of commands")
            print("3. Make sure file paths don't contain any special characters")
            print("4. Check that you have read permissions for these directories")
            raise ValueError("No audio files were processed successfully! Check the file paths and formats.")

        # Convert to numpy arrays
        X = np.array(X)
        y = np.array(y)

        print(f"Total {len(X)} audio files processed.")
        print(f"Each audio file has {X.shape[1]} features extracted.")

        # Data augmentation function
        def augment_data(X, y, augmentation_factor=2):
            X_augmented = []
            y_augmented = []
            
            for i in range(len(X)):
                # Add original data
                X_augmented.append(X[i])
                y_augmented.append(y[i])
                
                # Create new data by adding noise
                for j in range(augmentation_factor - 1):
                    noise_level = 0.005 * np.random.uniform()
                    augmented_features = X[i] + noise_level * np.random.normal(size=X[i].shape)
                    X_augmented.append(augmented_features)
                    y_augmented.append(y[i])
            
            return np.array(X_augmented), np.array(y_augmented)

        # Augment the dataset
        X, y = augment_data(X, y, augmentation_factor=3)
        print(f"After data augmentation: {len(X)} samples")

        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Reshape for LSTM (must be 3D)
        X_train = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
        X_test = X_test.reshape(X_test.shape[0], 1, X_test.shape[1])

        # Create model
        model = Sequential([
            LSTM(256, activation='relu', input_shape=(1, X_train.shape[2])),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            
            Dense(5, activation='softmax')  # 5 classes
        ])

        # Compile model
        model.compile(loss='categorical_crossentropy', 
                    optimizer='adam', 
                    metrics=['accuracy'])

        # Print model summary
        model.summary()

        # Early stopping and learning rate reducer
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

        # Train the model
        history = model.fit(X_train, y_train, epochs=50, batch_size=64, 
                            validation_data=(X_test, y_test),
                            callbacks=[reduce_lr, early_stopping])

        # Evaluate model
        loss, accuracy = model.evaluate(X_test, y_test)
        print(f"Test loss: {loss}")
        print(f"Test accuracy: {accuracy}")

        # Save the model
        model.save("voice_command_model.keras")
        print("Model saved as 'voice_command_model.keras'")

        return model

# Real-time audio recognition functions
def record_audio(duration=3, sr=16000):
    print("🎤 Start speaking...")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    print("✅ Audio recorded.")
    return np.squeeze(audio)

def preprocess_audio(audio, sr=16000):
    # Normalize
    audio = librosa.util.normalize(audio)
    
    # Handle duration
    if len(audio) < 3 * sr:
        audio = np.pad(audio, (0, 3 * sr - len(audio)), 'constant')
    elif len(audio) > 3 * sr:
        audio = audio[:3 * sr]
    
    # Extract MFCC features (match the same n_mfcc used during training)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfccs_scaled = np.mean(mfccs, axis=1)
    
    # Reshape for LSTM (3D)
    return mfccs_scaled.reshape(1, 1, -1)

def predict_command(model, port):
    audio = record_audio()
    features = preprocess_audio(audio)
    prediction = model.predict(features)
    
    # Get index of highest probability
    pred_index = np.argmax(prediction)
    
    # Map index to command
    commands = ["dur", "ileri git", "geri git", "saga dön", "sola dön"]
    predicted_label = commands[pred_index]
    
    # Print prediction and confidence
    confidence = prediction[0][pred_index] * 100
    print(f"🔊 Detected Command: {predicted_label} (Confidence: {confidence:.2f}%)")
    
    # Only attempt to send the command if confidence is above a threshold
    if confidence > 70:  # You can adjust this threshold
        # Send command
        send_bluetooth_command(predicted_label, port)
    else:
        print("⚠️ Confidence too low. Command not sent. Please try again.")
    
    return predicted_label

# Continuous listening mode with error recovery
def continuous_listening_mode(model, port):
    print("\n📱 CONTINUOUS LISTENING MODE ACTIVE")
    print("🔄 System will continuously listen for commands")
    print("📡 Maintaining persistent Bluetooth connection")
    print("⚠️ Press Ctrl+C to exit")
    
    # Initialize Bluetooth connection first
    initialize_bluetooth(port)
    
    connection_errors = 0
    try:
        while True:
            print("\n🎙 Listening for command...")
            try:
                predicted_command = predict_command(model, port)
                print(f"✅ Command '{predicted_command}' processed")
                connection_errors = 0  # Reset error counter on success
            except Exception as e:
                connection_errors += 1
                print(f"❌ Error in command detection/processing: {e}")
                
                if connection_errors > 3:
                    print("🔄 Multiple errors detected. Attempting to reinitialize Bluetooth...")
                    initialize_bluetooth(port)
                    connection_errors = 0
            
            # Add a short delay between listening cycles
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n🛑 Continuous listening stopped")
        if bt_connection is not None:
            try:
                bt_connection.close()
                print("✅ Bluetooth connection closed")
            except:
                pass

# Health check function to test Bluetooth connectivity
def test_bluetooth_connection(port):
    print(f"\n🔍 Testing Bluetooth connection on {port}...")
    
    # Close any existing connection
    global bt_connection
    if bt_connection is not None:
        try:
            bt_connection.close()
        except:
            pass
        bt_connection = None
    
    try:
        # Try to open the port
        bt_connection = serial.Serial(port, 9600, timeout=2)
        time.sleep(0.5)  # Give some time for the connection to stabilize
        
        # Try sending a command
        bt_connection.write(b'S')  # Send stop command for testing
        time.sleep(0.5)
        
        # Check for response
        if bt_connection.in_waiting:
            response = bt_connection.readline().decode('ascii', errors='ignore').strip()
            print(f"✅ Arduino responded: {response}")
        
        print(f"✅ Successfully connected to {port}")
        print("✅ Bluetooth connection test passed")
        return True
    except Exception as e:
        print(f"❌ Bluetooth connection test failed: {e}")
        print("⚠️ Available COM ports: " + ", ".join(list_available_com_ports() or ["None detected"]))
        print("\nTROUBLESHOOTING STEPS:")
        print("1. Make sure your Bluetooth module is powered on")
        print("2. Check if the Bluetooth module is paired with your computer")
        print("3. Verify that the correct COM port is selected")
        print("4. Try restarting the Bluetooth module or your computer")
        return False

# Main real-time recognition loop
if __name__ == "__main__":
    print("\n=== Voice Command Car Control System ===")
    print("Commands: dur (S), ileri git (R), geri git (L), saga dön (F), sola dön (B)")
    
    # Get available COM ports
    available_ports = list_available_com_ports()
    if available_ports:
        print("Available COM ports: " + ", ".join(available_ports))
        suggested_port = available_ports[0] if available_ports else "COM4"
    else:
        print("No COM ports detected. If your Bluetooth module is connected, try checking Device Manager.")
        suggested_port = "COM4"
    
    # Let user select the COM port
    port = input(f"Enter Bluetooth COM port (default is {suggested_port}): ") or suggested_port
    
    # Test the Bluetooth connection
    connection_ok = test_bluetooth_connection(port)
    if not connection_ok:
        retry = input("Connection test failed. Do you want to try a different COM port? (y/n): ")
        if retry.lower() == 'y':
            port = input("Enter a different COM port: ")
            connection_ok = test_bluetooth_connection(port)
            if not connection_ok:
                print("⚠️ Continuing with selected port despite connection issues.")
        else:
            print("⚠️ Continuing with selected port despite connection issues.")
    
    # Initialize model
    model = train_or_load_model()
    
    # Select mode
    print("\nSelect mode:")
    print("1. Manual mode (press Enter to record each command)")
    print("2. Continuous listening mode (automatic command detection)")
    print("3. Direct command mode (send commands without voice)")
    
    mode = input("Enter mode (1, 2, or 3): ")
    
    try:
        if mode == "2":
            continuous_listening_mode(model, port)
        elif mode == "3":
            # Direct command mode for testing
            print("\nDIRECT COMMAND MODE: Enter command number or 'exit' to quit")
            print("1: dur (S)")
            print("2: ileri git (R)")
            print("3: geri git (L)")
            print("4: saga dön (F)")
            print("5: sola dön (B)")
            
            # Initialize Bluetooth for direct command mode
            initialize_bluetooth(port)
            
            while True:
                cmd_input = input("Enter command number (1-5) or 'exit': ")
                if cmd_input.lower() == 'exit':
                    break
                
                try:
                    cmd_index = int(cmd_input) - 1
                    if 0 <= cmd_index < len(komutlar):
                        command = komutlar[cmd_index]
                        print(f"Sending command: {command}")
                        send_bluetooth_command(command, port)
                    else:
                        print("Invalid command number. Enter 1-5.")
                except ValueError:
                    print("Please enter a number (1-5) or 'exit'")
        else:
            # Manual mode (default)
            print("\nMANUAL MODE: Press Ctrl+C to exit")
            
            # Initialize Bluetooth for manual mode
            initialize_bluetooth(port)
            
            while True:
                input("\n🎙 Press Enter to start recording...")
                predict_command(model, port)
    except KeyboardInterrupt:
        print("\nExiting program...")
    finally:
        # Clean up Bluetooth connection
        if bt_connection is not None:
            try:
                bt_connection.close()
                print("Bluetooth connection closed")
            except:
                pass
