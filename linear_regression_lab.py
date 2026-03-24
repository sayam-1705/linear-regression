from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


def simple_scipy_regression() -> None:
    x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    y = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]

    slope, intercept, r, p, std_err = stats.linregress(x, y)

    def myfunc(value: float) -> float:
        return slope * value + intercept

    mymodel = list(map(myfunc, x))
    plt.figure(figsize=(8, 5))
    plt.scatter(x, y)
    plt.plot(x, mymodel)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Simple Linear Regression (SciPy)")
    plt.tight_layout()
    plt.show()

    print("\n=== SciPy Linear Regression ===")
    print("Regression Coefficients:", slope, "and", intercept)
    print("p-value=", p)
    print("R2 Score (correlation r)=", r)
    print("Standard Error=", std_err)
    print("Equation of line:")
    print("y=", round(slope, 2), "x +", round(intercept, 2), "+", round(std_err, 0))
    print("For x=11, y=", myfunc(11))


def housing_dataset_regression(csv_path: Path) -> None:
    if not csv_path.exists():
        print(
            f"\nSkipped housing dataset section: file not found at {csv_path}."
            " Place your CSV there and run again."
        )
        return

    df = pd.read_csv(csv_path, index_col=None)
    print("\n=== Housing Dataset Preview ===")
    print(df)

    print("\n=== Dataset Info ===")
    df.info()

    print("\n=== Dataset Description ===")
    print(df.describe())

    plt.figure(figsize=(12, 8))
    sns.heatmap(
        data=df.corr(numeric_only=True),
        annot=True,
        linecolor="white",
        linewidths=0.25,
        cbar=True,
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    y = df[["price"]]
    x = df[["area"]]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, random_state=42, train_size=0.7
    )

    reg = LinearRegression().fit(x_train, y_train)
    print("\n=== Housing Linear Regression (scikit-learn) ===")
    print("Regression Coefficient=", reg.coef_)
    print("Regression Intercept=", reg.intercept_)
    print("Mean Absolute Error=", mean_absolute_error(y_train, reg.predict(x_train)))
    print("Mean Squared Error=", mean_squared_error(y_train, reg.predict(x_train)))
    print(
        "Root Mean Squared Error=",
        np.sqrt(mean_squared_error(y_train, reg.predict(x_train))),
    )
    print("R2 Score=", reg.score(x_train, y_train))

    plt.figure(figsize=(8, 5))
    plt.scatter(x_train, y_train, color="black")
    plt.plot(x_train, reg.predict(x_train), color="red")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend(["Actual Output", "Predicted Output (Regression Line)"], loc="upper left")
    plt.title("Housing: Area vs Price")
    plt.tight_layout()
    plt.show()


def manual_dataset_regression() -> None:
    x = [[1], [2], [3], [4], [5], [6], [7], [8]]
    y = [14, 22, 24, 32, 36, 41, 44, 52]

    reg = LinearRegression().fit(x, y)

    print("\n=== Manual Dataset Linear Regression (scikit-learn) ===")
    print("Actual Output=", y)
    print("Predicted Output=", reg.predict(x))
    print("Regression Coefficient=", reg.coef_)
    print("Regression Intercept=", reg.intercept_)
    print("Mean Absolute Error=", mean_absolute_error(y, reg.predict(x)))
    print("Mean Squared Error=", mean_squared_error(y, reg.predict(x)))
    print("Root Mean Squared Error=", np.sqrt(mean_squared_error(y, reg.predict(x))))
    print("R2 Score=", reg.score(x, y))

    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, color="green")
    plt.plot(x, reg.predict(x), color="red", marker="*")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend(["Actual Output", "Predicted Output (Regression Line)"], loc="upper left")
    plt.title("Manual Sample Regression")
    plt.tight_layout()
    plt.show()


def main() -> None:
    simple_scipy_regression()
    housing_dataset_regression(Path("data") / "Housing.csv")
    manual_dataset_regression()


if __name__ == "__main__":
    main()
