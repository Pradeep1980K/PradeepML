
class Pipeline:

    def __init__(self, steps):
        if not steps:
            raise ValueError("Pipeline must contain at least one step.")

        self.steps = steps
        self._is_fitted = False

        names = [name for name, _ in steps]

        if len(names) != len(set(names)):
            raise ValueError("Step names must be unique.")

        for name, transformer in steps[:-1]:
            if not callable(getattr(transformer, "fit_transform", None)):
                raise TypeError(
                    f"{name} must implement fit_transform()."
                )

            if not callable(getattr(transformer, "transform", None)):
                raise TypeError(
                    f"{name} must implement transform()."
                )

        final_name, final_estimator = steps[-1]

        if not callable(getattr(final_estimator, "fit", None)):
            raise TypeError(
                f"{final_name} must implement fit()."
            )

        if not callable(getattr(final_estimator, "predict", None)):
            raise TypeError(
                f"{final_name} must implement predict()."
            )

    def fit(self, X, y):
        self._is_fitted = False

        X_transformed = X

        # Train each preprocessing component
        for name, transformer in self.steps[:-1]:
            X_transformed = transformer.fit_transform(X_transformed)

        # Train the final ML model
        final_name, estimator = self.steps[-1]

        estimator.fit(X_transformed, y)

        self._is_fitted = True

        return self

    def predict(self, X):
        if not self._is_fitted:
            raise ValueError("Pipeline must be fitted first.")

        X_transformed = X

        # Apply previously learned transformations
        for name, transformer in self.steps[:-1]:
            X_transformed = transformer.transform(X_transformed)

        # Generate predictions
        final_name, estimator = self.steps[-1]

        return estimator.predict(X_transformed)
