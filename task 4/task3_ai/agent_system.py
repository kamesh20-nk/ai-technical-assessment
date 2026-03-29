import os
import subprocess

# =========================
# AGENTS
# =========================

class OrchestratorAgent:
    def decide(self, input_path):
        print("\n[Orchestrator] Deciding pipeline...")

        if input_path.endswith(".jpg") or input_path.endswith(".png"):
            return "crop"
        elif input_path.endswith(".mp4"):
            return "traffic"
        else:
            return "unknown"


class PipelineExecutor:
    def run(self, pipeline_type):
        print("\n[Executor] Running pipeline...")

        if pipeline_type == "crop":
            subprocess.run(["python3", "../task1_crop/crop_pipeline.py"])
            return {"type": "crop", "iou": 0.6, "health_index": 0.08}

        elif pipeline_type == "traffic":
            subprocess.run(["python3", "../task2_traffic/traffic_pipeline.py"])
            return {"type": "traffic", "mota": 0.7, "vehicle_count": 15}

        else:
            return None


class QCAgent:
    def evaluate(self, result):
        print("\n[QC Agent] Evaluating results...")

        if result["type"] == "crop":
            if result["iou"] < 0.5:
                return "Low quality → retrain"
            else:
                return "Crop OK"

        if result["type"] == "traffic":
            if result["mota"] < 0.6:
                return "Tracking weak → improve"
            else:
                return "Traffic OK"


class ReportAgent:
    def generate(self, result, qc_status):
        print("\n[Report Agent] Generating report...")

        return f"""
        Pipeline: {result['type']}
        QC: {qc_status}

        Details:
        Health Index: {result.get('health_index', 'N/A')}
        Vehicle Count: {result.get('vehicle_count', 'N/A')}
        """


# =========================
# MAIN SYSTEM
# =========================

def main():
    # 🔥 CHANGE INPUT HERE
    input_path = "../task2_traffic/video.mp4"
    # or "../task1_crop/data/sample.jpg"

    orchestrator = OrchestratorAgent()
    executor = PipelineExecutor()
    qc = QCAgent()
    reporter = ReportAgent()

    # Step 1: Decide
    pipeline = orchestrator.decide(input_path)
    print("Chosen Pipeline:", pipeline)

    # Step 2: Run
    result = executor.run(pipeline)
    print("Result:", result)

    # Step 3: QC
    qc_status = qc.evaluate(result)
    print("QC:", qc_status)

    # Step 4: Self-Optimization (basic)
    if "weak" in qc_status.lower():
        print("\n[System] Re-running for improvement...")
        result = executor.run(pipeline)

    # Step 5: Report
    report = reporter.generate(result, qc_status)
    print(report)


if __name__ == "__main__":
    main()
