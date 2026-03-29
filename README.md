 Overview
This project implements a complete AI pipeline integrating:
- Crop detection & health analysis (Task 1)
- Vehicle detection & traffic analysis (Task 2)
- Agent-based orchestration system (Task 3)
- System architecture & MLOps design (Task 4)

---

 Project Structure

task1_crop/
task2_traffic/
task3_ai/
README.md

---

 Setup

pip install opencv-python numpy ultralytics

---

 Run

 Task 1 (Crop Pipeline)
python3 crop_pipeline.py

 Task 2 (Traffic Pipeline)
python3 traffic_pipeline.py

 Task 3 (Agent System)
python3 agent_system.py

---

 Outputs

- Task 1: GeoJSON file (crop detection + health)
- Task 2: output.mp4 (annotated video), heatmap.png
- Task 3: automated report + pipeline execution

---

 Dataset

Dataset not included due to size constraints.
Use:
- DeepGlobe dataset
- VisDrone dataset

---

 Notes

This system is designed to be lightweight and runnable on limited hardware without GPU dependencies.
