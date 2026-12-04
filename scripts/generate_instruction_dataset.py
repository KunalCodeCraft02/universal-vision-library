"""Generate the versioned 100-item natural-language compiler evaluation set."""

import json
from pathlib import Path


GROUPS = [
    ("hands", "ready", ["hands.entities"], ["hands"], [
        "Detect visible hands", "Find hands in the frame", "Recognize when a hand is present", "Report detected hands",
        "Tell me whether any hands are visible", "Look for hands in the image", "Identify hand entities", "Detect a person's hand",
        "Observe the hands in view", "Check whether hands appear in this frame",
    ]),
    ("hands", "ready", ["hands.entities", "hands.tracking"], ["hands"], [
        "Track both hands across frames", "Follow each visible hand over time", "Keep hand identities stable between frames",
        "Track a person's left and right hands", "Maintain IDs for detected hands", "Track up to two hands",
        "Follow both hands as they move", "Keep tracking each hand between frames", "Monitor the same hands across video frames",
        "Assign persistent tracks to hands",
    ]),
    ("hands", "unsupported", ["hands.gesture_classification"], ["hands"], [
        "Detect a closed fist", "Recognize when the hand forms a fist", "Tell whether fingers are extended",
        "Detect an open palm gesture", "Classify the hand gesture as thumbs up", "Recognize a peace sign",
        "Detect when both hands make closed fists", "Check whether the fingers are curled", "Identify a waving hand gesture",
        "Tell whether the index finger is pointing",
    ]),
    ("face", "ready", ["face.entities"], ["face"], [
        "Detect visible faces", "Find faces in the camera frame", "Report each detected face", "Check whether a face is present",
        "Identify face entities in the image", "Look for faces in this frame", "Detect one or more faces", "Observe visible faces",
        "Tell me if anyone's face is in view", "Locate faces in the scene",
    ]),
    ("face", "unsupported", ["face.eye_state"], ["face"], [
        "Detect when both eyes are closed", "Tell whether the person closes their eyes", "Recognize a blink",
        "Check if the left eye is open", "Detect closed eyes in a face", "Monitor eye state over time",
        "Tell whether someone is winking", "Detect when a user closes both eyes", "Measure how long the eyes stay closed",
        "Recognize a person's eye state",
    ]),
    ("body", "ready", ["body.entities", "body.landmarks"], ["body"], [
        "Detect body landmarks", "Find full body poses in the frame", "Report human skeleton keypoints", "Locate a person's joints",
        "Detect body landmark points", "Find the visible body in this image", "Track pose landmarks for each person",
        "Return full-body keypoints", "Detect a human body and its landmarks", "Observe pose keypoints in the video",
    ]),
    ("body", "unsupported", ["body.posture_classification"], ["body"], [
        "Detect when a person sits down", "Classify the person as standing or sitting", "Recognize a slouching posture",
        "Tell whether the person is crouching", "Detect a person lying down", "Classify the body posture as seated",
        "Recognize when someone kneels", "Detect the person standing straight", "Tell whether the user is bending over",
        "Recognize a person taking a sitting posture",
    ]),
    ("objects", "ready", ["objects.entities", "objects.classification"], ["objects"], [
        "Detect cars in the image", "Find bottles in the scene", "Classify visible objects", "Detect people and chairs as objects",
        "Identify the object class for each detection", "Look for a cup in the frame", "Detect a bicycle", "Find all visible vehicles",
        "Recognize a book in the image", "Report object labels and detections",
    ]),
    ("objects", "clarification", ["objects.entities", "objects.classification", "objects.bounding_box"], ["objects"], [
        "Detect a car entering the defined region", "Alert when a bottle enters the monitored zone",
        "Find objects entering the region", "Detect a vehicle crossing into the area", "Tell when a person enters the region",
        "Detect when a car enters region [0.1, 0.2, 0.8, 0.9]", "Report a bottle entering region [0.2, 0.1, 0.7, 0.8]",
        "Detect a car inside region [0.0, 0.0, 0.5, 0.5]", "Find objects that enter region [0.3, 0.2, 0.9, 0.8]",
        "Notify me when a vehicle enters region [0.1, 0.1, 0.9, 0.9]",
    ]),
    ("relationships_temporal", "unsupported", ["relationships.touching"], ["relationships"], [
        "Detect when a person picks up a bottle", "Tell when a hand touches a cup", "Alert when a person is near a car",
        "Detect a face oriented toward an object", "Find when someone puts a book on a table",
    ]),
    ("temporal_sequences", "ready", ["face.entities", "hands.entities"], ["face", "hands"], [
        "Detect a face and then a hand", "First detect a hand and then detect a face", "When a face appears followed by a hand, emit an event",
        "Detect a hand appearing and then a face appearing", "Watch for a face first and a hand second",
    ]),
]


def main() -> None:
    records = []
    for category, disposition, features, modules, instructions in GROUPS:
        for index, instruction in enumerate(instructions):
            expected_disposition = disposition
            if category == "objects" and disposition == "clarification" and index >= 5:
                expected_disposition = "ready"
            records.append({
                "instruction": instruction,
                "category": category,
                "expected_disposition": expected_disposition,
                "expected_modules": modules,
                "expected_features": features,
            })
    assert len(records) == 100
    destination = Path(__file__).resolve().parents[1] / "data" / "instruction_eval.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} instructions to {destination}")


if __name__ == "__main__":
    main()
