def extract_landmarks(hand_landmarks):
    data = []

    x0 = hand_landmarks.landmark[0].x
    y0 = hand_landmarks.landmark[0].y

    for lm in hand_landmarks.landmark:
        data.append(lm.x - x0)
        data.append(lm.y - y0)

    return data
