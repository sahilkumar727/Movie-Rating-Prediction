# Architecture — Movie Rating Prediction

## Workflow

```mermaid
flowchart TD
    A[MovieLens 100K u.data] --> B[Load tab-separated ratings]
    B --> C[Validate user_id, movie_id, rating]
    C --> D[Train/Test Split]
    D --> E[Feature Pipeline]
    E --> F[One-hot encode user_id and movie_id]
    F --> G[Ridge Regression]
    G --> H[Predicted ratings]
    H --> I[Clip predictions to 1–5]
    I --> J[MAE and RMSE]
    I --> K[Actual vs Predicted plot]
```

## Components
1. **Input:** MovieLens 100K `u.data` ratings file.
2. **Preparation:** Parse user ID, movie ID and rating; remove invalid records.
3. **Split:** Reproducible 80/20 hold-out split.
4. **Encoding:** OneHotEncoder handles user/movie identifiers, including unseen IDs.
5. **Estimator:** Ridge regression in a scikit-learn Pipeline.
6. **Evaluation:** MAE and RMSE; diagnostic scatter plot.

## Notes
The model learns rating tendencies associated with user and movie IDs. It is a baseline, not a production recommendation service. Random splitting does not test temporal generalization or cold-start users/items.
