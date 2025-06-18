We recently released continue finetuning Dia-TTS for Malaysian context,

1. https://huggingface.co/mesolitica/Malaysian-Dia-1.6B, trained on entire [Malaysian Emilia](https://huggingface.co/datasets/mesolitica/Malaysian-Emilia), great on diversity but not so much for audio quality and speaker consistency.
- Diarizer pipeline from Pyannote is not perfect, some of the pseudolabeled speakers contain multiple speakers.
- Original Emilia did not save proper bitrate for MP3 24k sample rate, check out https://github.com/open-mmlab/Amphion/issues/436, basically even though the audio save in 24k sample rate but the actual quality in 16k sample rate.
- Great on diversity voice conversion such as synthetic speech instructions.

2. https://huggingface.co/mesolitica/Malaysian-Podcast-Dia-1.6B, trained on Malaysian and Singaporean podcasts from [Malaysian-Emilia-v2](https://huggingface.co/datasets/mesolitica/Malaysian-Emilia-v2), great on audio quality but lack of speaker diversity.
- Only trained on podcasts only and permutation similarity at least 80% based on Titanet Large Speaker Embedding, check out https://github.com/mesolitica/malaya-speech/blob/master/session/sesame-tts/podcast/prepare-stage2.ipynb,

```python
vectors = []
for i in range(0, len(ys), 4):
    vectors_ = model(ys[i: i + 4])
    vectors.append(vectors_)

cosine = cosine_similarity(np.concatenate(vectors))

for speaker in speakers.keys():
    data_ = []
    for row in speakers[speaker]:
        for row_ in speakers[speaker]:
            if row == row_:
                continue
            
            if cosine[row, row_] < 0.8:
                continue

            data_.append({
                'reference_audio': speakers[speaker][row]['audio'],
                'reference_text': speakers[speaker][row]['transcription'],
                'target_audio': speakers[speaker][row_]['audio'],
                'target_text': speakers[speaker][row_]['transcription'],
            })
```

- Save in proper bitrate for MP3 24k sample rate.
- Great on podcast quality voice conversion but required clean audio reference to make it better.

## Install library

```bash
pip3 install git+https://github.com/mesolitica/dia-fix-compile
```

This fork is to skip torch compile on encoder side. Most of the time encoder input is dynamic length especially you are doing batch inference and the feed forward on encoder side only happened once.

## How to clone

### Context switching

### Filler sound

### Podcast style