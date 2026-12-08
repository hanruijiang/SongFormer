"""Label IDs for the pretrained eight-class inference mode."""

DATASET_ID = 5

ID_TO_LABEL = {
    0: "intro",
    1: "verse",
    2: "chorus",
    3: "bridge",
    4: "inst",
    5: "outro",
    6: "silence",
    26: "pre-chorus",
}

ALLOWED_LABEL_IDS = tuple(ID_TO_LABEL)
