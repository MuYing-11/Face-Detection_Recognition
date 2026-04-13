"""
=============================================================
  REAL-TIME FACE RECOGNITION — Drone College Project
=============================================================

HOW IT WORKS:
  1. It loads all enrolled faces from the 'known_faces/' folder
  2. It opens your webcam (or drone camera feed)
  3. For every frame, it detects faces and compares them
     against the enrolled faces using ArcFace embeddings
  4. It draws a box around each face with the person's name

REQUIREMENTS:
  pip install insightface opencv-python numpy onnxruntime

HOW TO USE:
  - First, enroll people by running:  python enroll.py
  - Then run this file:               python recognize.py
=============================================================
"""

import cv2
import numpy as np
import pickle
import os
import time
from insightface.app import FaceAnalysis

# ── Configuration ─────────────────────────────────────────
SIMILARITY_THRESHOLD = 0.50   # Lower = stricter matching (0 to 1)
VISITOR_THRESHOLD    = 0.45   # Threshold for matching returning visitors
DATABASE_FILE        = "face_database.pkl"  # Where enrolled faces are saved
VISITOR_DB_FILE      = "visitor_database.pkl"  # Auto-registered visitors
CAMERA_INDEX         = 0      # 0 = default webcam. Change if using USB camera.
VISITOR_SAVE_INTERVAL = 30    # Save visitor DB every N seconds
# ──────────────────────────────────────────────────────────


def load_database():
    """Load the enrolled faces database from disk."""
    if not os.path.exists(DATABASE_FILE):
        print(f"[ERROR] Database file '{DATABASE_FILE}' not found.")
        print("[INFO]  Please run 'python enroll.py' first to register faces.")
        return {}

    with open(DATABASE_FILE, "rb") as f:
        database = pickle.load(f)

    print(f"[INFO] Loaded {len(database)} person(s) from database:")
    for name in database:
        print(f"       - {name} ({len(database[name])} photo(s))")
    return database


def cosine_similarity(embedding1, embedding2):
    """
    Measure how similar two face embeddings are.
    Returns a score between -1 and 1. Higher = more similar.
    Score > 0.50 usually means same person.
    """
    dot_product = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    return dot_product / (norm1 * norm2)


def identify_face(face_embedding, database):
    """
    Compare a detected face against everyone in the database.
    Returns the best matching name and their similarity score.
    """
    best_name  = "Unknown"
    best_score = -1

    for name, stored_embeddings in database.items():
        # A person may have multiple enrolled photos.
        # We check against all of them and take the best match.
        for stored_embedding in stored_embeddings:
            score = cosine_similarity(face_embedding, stored_embedding)
            if score > best_score:
                best_score = score
                best_name  = name

    # If the best score doesn't meet our threshold, mark as Unknown
    if best_score < SIMILARITY_THRESHOLD:
        best_name = "Unknown"

    return best_name, best_score


def load_visitor_database():
    """Load the auto-registered visitor database from disk."""
    if not os.path.exists(VISITOR_DB_FILE):
        return {"next_id": 1, "visitors": {}}

    with open(VISITOR_DB_FILE, "rb") as f:
        data = pickle.load(f)

    # Ensure required keys exist (handles old-format files)
    if "next_id" not in data:
        data["next_id"] = 1
    if "visitors" not in data:
        data["visitors"] = {}

    print(f"[INFO] Loaded {len(data['visitors'])} visitor(s) from visitor database")
    return data


def save_visitor_database(visitor_db):
    """Save the visitor database to disk."""
    with open(VISITOR_DB_FILE, "wb") as f:
        pickle.dump(visitor_db, f)


def match_visitor(face_embedding, visitor_db):
    """
    Compare a detected face against all registered visitors.
    Returns (visitor_id, score) if matched, or (None, -1) if no match.
    """
    best_id    = None
    best_score = -1

    for visitor_id, visitor_data in visitor_db["visitors"].items():
        for stored_embedding in visitor_data["embeddings"]:
            score = cosine_similarity(face_embedding, stored_embedding)
            if score > best_score:
                best_score = score
                best_id    = visitor_id

    if best_score >= VISITOR_THRESHOLD:
        return best_id, best_score
    return None, -1


def register_visitor(face_embedding, visitor_db):
    """
    Register a new visitor with a unique static ID.
    Returns the assigned visitor ID.
    """
    visitor_id = f"VISITOR_{visitor_db['next_id']:03d}"
    visitor_db["visitors"][visitor_id] = {
        "embeddings": [face_embedding.copy()],
        "first_seen": time.strftime("%Y-%m-%d %H:%M:%S"),
        "last_seen": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sightings": 1,
    }
    visitor_db["next_id"] += 1
    print(f"[NEW VISITOR] {visitor_id} registered")
    return visitor_id


def update_visitor(visitor_id, face_embedding, visitor_db):
    """
    Update an existing visitor's record with a new sighting.
    Keeps up to 10 embeddings per visitor for better matching.
    """
    visitor = visitor_db["visitors"][visitor_id]
    visitor["last_seen"] = time.strftime("%Y-%m-%d %H:%M:%S")
    visitor["sightings"] += 1

    # Store new embedding (keep max 10 to limit memory)
    if len(visitor["embeddings"]) < 10:
        visitor["embeddings"].append(face_embedding.copy())
    else:
        # Replace the oldest embedding with the new one
        visitor["embeddings"] = visitor["embeddings"][1:] + [face_embedding.copy()]


def draw_face_box(frame, bbox, name, score, is_known):
    """
    Draw a colored rectangle and label on the frame.
    Green = known/authorized person
    Red   = unknown person
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]

    # Choose color based on status: green=known, yellow=visitor, red=unknown
    if is_known:
        color = (0, 200, 0)       # Green for enrolled persons
    elif name.startswith("VISITOR_"):
        color = (0, 200, 220)     # Yellow for auto-registered visitors
    else:
        color = (0, 0, 220)       # Red for unknown

    # Draw the rectangle around the face
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Prepare the label text
    if is_known:
        label = f"{name}  ({score:.2f})"
    elif name.startswith("VISITOR_"):
        label = f"{name}  ({score:.2f})"
    else:
        label = "Unknown"

    # Draw a filled background behind the text so it's readable
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(
        frame,
        (x1, y1 - label_size[1] - 10),
        (x1 + label_size[0] + 10, y1),
        color, -1  # -1 means filled
    )

    # Draw the label text
    cv2.putText(
        frame, label,
        (x1 + 5, y1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
        (255, 255, 255),  # White text
        2
    )

    return frame


def main():
    print("\n" + "="*55)
    print("   FACE RECOGNITION SYSTEM — Starting Up")
    print("="*55)

    # ── Step 1: Load the enrolled faces database ───────────
    database = load_database()
    # Note: we don't abort if database is empty — visitors can still be tracked

    # ── Step 1b: Load the visitor database ──────────────────
    visitor_db = load_visitor_database()
    last_save_time = time.time()

    # ── Step 2: Load the ArcFace model ─────────────────────
    print("\n[INFO] Loading ArcFace model (downloads on first run ~300MB)...")
    # buffalo_l = ArcFace with ResNet-50 — best free model available
    # det_size  = resolution for face detection (lower = faster)
    face_app = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"]  # Use CPU (no GPU needed)
    )
    face_app.prepare(ctx_id=0, det_size=(640, 640))
    print("[INFO] Model loaded successfully!")

    # ── Step 3: Open the camera ────────────────────────────
    print(f"\n[INFO] Opening camera (index {CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("[ERROR] Could not open camera. Check CAMERA_INDEX setting.")
        return

    print("[INFO] Camera opened. Press 'Q' to quit.\n")

    # ── Step 4: Main loop — process each frame ─────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera.")
            break

        # Convert BGR (OpenCV default) to RGB (what InsightFace expects)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect all faces in this frame + get their embeddings
        detected_faces = face_app.get(rgb_frame)

        # Process each detected face
        for face in detected_faces:
            # Get the 512-dimensional face embedding (the "fingerprint")
            embedding = face.embedding

            # First: compare against enrolled database
            name, score = identify_face(embedding, database)
            is_known = name != "Unknown"

            # Second: if not enrolled, check against visitor database
            if not is_known:
                visitor_id, visitor_score = match_visitor(embedding, visitor_db)
                if visitor_id:
                    # Returning visitor — update their record
                    name = visitor_id
                    score = visitor_score
                    update_visitor(visitor_id, embedding, visitor_db)
                else:
                    # Brand new person — register as visitor
                    name = register_visitor(embedding, visitor_db)
                    score = 1.0  # Just registered, perfect self-match

            # Draw the result on the frame
            frame = draw_face_box(frame, face.bbox, name, score, is_known)

        # Show the frame count and face count on screen
        info_text = f"Faces: {len(detected_faces)}  |  Visitors: {len(visitor_db['visitors'])}"
        cv2.putText(frame, info_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        # Periodically save the visitor database to disk
        if time.time() - last_save_time >= VISITOR_SAVE_INTERVAL:
            save_visitor_database(visitor_db)
            last_save_time = time.time()

        # Show "Q to quit" reminder
        cv2.putText(frame, "Press Q to quit", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        # Display the frame
        cv2.imshow("Face Recognition — Drone Project", frame)

        # Press 'q' or 'Q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[INFO] Quit signal received.")
            break

    # ── Cleanup ────────────────────────────────────────────
    save_visitor_database(visitor_db)
    print(f"[INFO] Visitor database saved ({len(visitor_db['visitors'])} visitors)")
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera released. Goodbye!")


if __name__ == "__main__":
    main()
