"""from gtts import gTTS
import os

def speak(text):
    tts = gTTS(text=text, lang='en')
    tts.save("voice.mp3")
    os.system("afplay voice.mp3")  # Use 'start voice.mp3' on Windows"""

from gtts import gTTS
import os
def speak(text, save_to_file=False, filename="voice.mp3", play_audio=True):
    tts = gTTS(text=text, lang='en')
    tts.save(filename)

    if play_audio:
        # On Mac
        os.system(f"afplay {filename}")
        # On Windows use:
        # os.system(f"start {filename}")
    
    if save_to_file:
        return filename
