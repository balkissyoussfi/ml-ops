from prefect import serve
from pipeline_prefect import all_flow, train_flow, evaluate_flow, code_flow

if __name__ == "__main__":
    all_dep = all_flow.to_deployment(
        name="ml-pipeline-all",
        cron="0 2 * * *",
        tags=["full-pipeline", "mlops"],
    )
    train_dep = train_flow.to_deployment(
        name="ml-pipeline-train",
        interval=86400,
        tags=["train", "mlops"],
    )
    eval_dep = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["evaluation", "mlops"],
    )
    code_dep = code_flow.to_deployment(
        name="ml-pipeline-code",
        tags=["code", "mlops"],
    )
    serve(all_dep, train_dep, eval_dep, code_dep)
