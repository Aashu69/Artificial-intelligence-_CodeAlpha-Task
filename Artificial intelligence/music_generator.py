import os
import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense, Activation # type: ignore
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint

# Step 1: Extract notes from MIDI files
def extract_notes(midi_dir='midi_songs'):
    notes = []
    for file in os.listdir(midi_dir):
        if file.endswith(".mid"):
            midi = converter.parse(os.path.join(midi_dir, file))
            print(f"Parsing {file}")
            parts = instrument.partitionByInstrument(midi)
            if parts:
                notes_to_parse = parts.parts[0].recurse()
            else:
                notes_to_parse = midi.flat.notes
            for element in notes_to_parse:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(str(n) for n in element.normalOrder))
    return notes

# Step 2: Prepare input and output sequences
def prepare_sequences(notes, sequence_length=100):
    pitchnames = sorted(set(notes))
    note_to_int = dict((note, number) for number, note in enumerate(pitchnames))

    network_input = []
    network_output = []

    for i in range(len(notes) - sequence_length):
        seq_in = notes[i:i + sequence_length]
        seq_out = notes[i + sequence_length]
        network_input.append([note_to_int[n] for n in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)
    network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
    network_input = network_input / float(len(pitchnames))
    network_output = to_categorical(network_output)

    return network_input, network_output, note_to_int, pitchnames

# Step 3: Build the LSTM model
def create_model(input_shape, output_units):
    model = Sequential()
    model.add(LSTM(512, input_shape=input_shape, return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(512))
    model.add(Dense(256))
    model.add(Dropout(0.3))
    model.add(Dense(output_units))
    model.add(Activation('softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

# Step 4: Generate notes from trained model
def generate_notes(model, network_input, pitchnames, note_to_int, num_generate=300):
    int_to_note = dict((number, note) for note, number in note_to_int.items())
    start = np.random.randint(0, len(network_input) - 1)
    pattern = network_input[start]
    prediction_output = []

    for note_index in range(num_generate):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        prediction_input = prediction_input / float(len(pitchnames))

        prediction = model.predict(prediction_input, verbose=0)
        index = np.argmax(prediction)
        result = int_to_note[index]
        prediction_output.append(result)

        pattern = np.append(pattern, index)
        pattern = pattern[1:]

    return prediction_output

# Step 5: Convert predictions to MIDI
def create_midi(prediction_output, output_file='output.mid'):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        if '.' in pattern or pattern.isdigit():
            notes_in_chord = pattern.split('.')
            notes = [note.Note(int(n)) for n in notes_in_chord]
            for n in notes:
                n.storedInstrument = instrument.Piano()
            chord_obj = chord.Chord(notes)
            chord_obj.offset = offset
            output_notes.append(chord_obj)
        else:
            n = note.Note(pattern)
            n.offset = offset
            n.storedInstrument = instrument.Piano()
            output_notes.append(n)

        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp=output_file)
    print(f"🎵 Saved generated music as {output_file}")

# 🔁 Main function
if __name__ == "__main__":
    notes = extract_notes('midi_songs')  # put MIDI files here
    network_input, network_output, note_to_int, pitchnames = prepare_sequences(notes)
    
    model = create_model((network_input.shape[1], network_input.shape[2]), len(pitchnames))
    
    # Checkpoint to save best model
    checkpoint = ModelCheckpoint('weights.hdf5', monitor='loss', save_best_only=True, mode='min')
    model.fit(network_input, network_output, epochs=20, batch_size=64, callbacks=[checkpoint])

    # Load best weights
    model.load_weights("weights.hdf5")
    prediction_output = generate_notes(model, network_input, pitchnames, note_to_int)
    create_midi(prediction_output)
