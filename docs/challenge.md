## Part I - Model operationalization
### Model selection


The notebook evaluates six candidate models, combining two algorithms (XGBoost and Logistic Regression), two feature configurations (full feature space and top 10 most relevant variables), and both balanced and unbalanced training setups.

From those experiments, three conclusions stand out. First, there is no noticeable performance difference between XGBoost and Logistic Regression. Second, restricting the model to the 10 most important features does not materially reduce predictive performance. Third, class balancing improves the model's ability to detect delayed flights by increasing recall for the positive class (`delay = 1`).

Based on those findings, the final production candidates are the balanced models trained on the top 10 features: `xgb_model_2` and `reg_model_2`. I selected `reg_model_2` as the production model because it preserves the predictive behavior observed in the notebook while providing a simpler, more interpretable, and easier-to-operationalize solution. Given the similar performance reported in the notebook, Logistic Regression offers a better trade-off for deployment in an API-based service, with lower implementation complexity and fewer operational dependencies than XGBoost.

## Part II - API implementation

### API implementation

The model was operationalized through a FastAPI service, as required by the challenge. The API exposes two endpoints:

- `GET /health`: returns a simple health-check response with `{"status": "OK"}`.
- `POST /predict`: receives a batch of flights and returns delay predictions in the format `{"predict": [...]}`.

For the prediction workflow, the service initializes a `DelayModel` instance from the historical dataset available in `data/data.csv`. The model is trained once at application startup and then reused for inference requests. This avoids unnecessary retraining during runtime and keeps the prediction path lightweight and deterministic.

The request contract was modeled using Pydantic so the API can validate the expected payload structure before running inference. On top of that, I added domain validation for the three fields used by the model at serving time: `OPERA`, `TIPOVUELO`, and `MES`. Valid values are derived from the training dataset, which keeps the validation logic consistent with the data used to fit the model.

If any incoming record contains values outside the supported domain, the service returns HTTP 400. This behavior was intentionally implemented to match the expected contract defined by the provided tests.

From an implementation perspective, the API reuses the same preprocessing logic defined in `model.py`, ensuring consistency between training and inference. This avoids discrepancies between the offline modeling workflow and the online prediction path and keeps the solution easier to maintain.

### Technical decisions

- FastAPI was used because it is explicitly required by the challenge and provides a clean structure for request validation and endpoint definition.
- The model is trained once at startup instead of per request, reducing latency and eliminating unnecessary computation during inference.
- Validation is split into two layers: schema validation through Pydantic and business/domain validation against known dataset values.
- The prediction endpoint depends on the same preprocessing pipeline implemented in `model.py`, which keeps the serving logic aligned with the training logic.
- A compatible `anyio` version was pinned in `requirements.txt` to ensure the provided API tests run correctly with the current FastAPI/Starlette stack.

## Part III - Deployment

### Containerization

The API was containerized with Docker in order to create a reproducible runtime for deployment. The runtime image is based on `python:3.10-slim`, which keeps the container lightweight while staying compatible with the dependencies used in the project.

The container setup installs only runtime dependencies from `requirements.txt`, copies the application source code and dataset, exposes port `8000`, and starts the service with Uvicorn using `challenge.api:app` as the ASGI entrypoint.

A `.dockerignore` file was also added to exclude unnecessary local artifacts such as virtual environments, test caches, reports, and Git metadata. This reduces the Docker build context and keeps the image build process cleaner and more efficient.

### Local validation

Before public deployment, the containerized service was validated locally by:
- building the image successfully,
- running the container on port `8000`,
- calling `GET /health`,
- calling `POST /predict` with a valid payload.

This confirmed that the API behaves correctly inside the containerized runtime before moving to a cloud deployment target.

### Public deployment

The containerized API was deployed to Google Cloud Run using a public service configuration. The final deployed endpoint is:

`https://challenge-mle-api-945078284144.us-central1.run.app`

After deployment, the service was validated by calling both `/health` and `/predict` on the public URL. The deployment URL was then added to the `Makefile` so the stress test can target the live service, as required by the challenge.

## Part IV - CI/CD

> Correction, December 2026: these workflows were written in March 2026 and GitHub had no recorded runs of them until this branch. Statements below describe the design.

### Continuous Integration

A GitHub Actions workflow was added under `.github/workflows/ci.yml` to automate validation of the application on every relevant code change. The CI pipeline is responsible for installing the project dependencies and running the provided automated tests for both the model and the API layers.

This ensures that changes in `model.py`, `api.py`, dependency management, or request handling are validated automatically before being considered part of the release branch. The objective of this workflow is to keep the repository in a deployable state and reduce the risk of regressions across the main components of the solution.

### Continuous Delivery

A second GitHub Actions workflow was added under `.github/workflows/cd.yml` to automate the deployment process. The CD pipeline is triggered from the main release branch and performs the build and deployment steps required to publish the containerized API to Google Cloud Run.

The workflow authenticates against Google Cloud, builds the Docker image, pushes it to Artifact Registry, and deploys the latest version of the service to Cloud Run. This keeps the deployment process reproducible and aligned with the runtime validated locally during Part III.

### Operational considerations

- CI and CD were intentionally separated so that validation and deployment responsibilities remain clearly isolated.
- The release branch (`main`) was preserved as the official branch for production-ready code, while feature branches were used to keep the development history organized.
- The deployment workflow depends on GitHub repository secrets for Google Cloud authentication, avoiding hardcoded credentials in the repository.
- This setup provides a lightweight but production-aligned automation layer consistent with the scope of the challenge.

## Part V - Held-out evaluation (added December 2026)

The provided test fits on all the data and scores a part of it. `python -m challenge.evaluate` fits only on the training side of each split.

| Measure, threshold 0.50 | Random split, 33% | October to December |
|---|---|---|
| ROC AUC | 0.640 | 0.586 |
| Delayed flights caught | 68.8% | 51.0% |
| Flagged flights that were delayed | 24.8% | 27.1% |
| Accuracy | 55.0% | 57.9% |

Five of the ten features are months. Trained on January to September, the model has never seen October, November or December set, so those columns carry no information. One year of data cannot separate seasonality from one-off events.

### Fixes made with it

- An empty batch returned HTTP 500. It now returns 400.
- `predict()` on an unfitted model trained itself on invented labels. It now trains on the bundled data.
- `make model-test` and `make api-test` failed from the root folder. They now run there.
- Deployment waits for the tests, tries the new revision without traffic, and returns to the previous revision if the public check fails. This workflow has not been run yet.

### Known limits

- Dependencies are pinned to the versions of the original challenge and are old. Updating them needs its own change.
- The service trains at start-up, which adds to a cold start of about 13 seconds.
- Deployment uses a stored service account key. Workload identity federation would be safer.
