import pandas as pd

# Load the dataset
df = pd.read_csv("crime1.csv")

# Determining the average, median, standard deviation, maximum and minimum value.
average_violent_crime = df["ViolentCrimesPerPop"].mean()
median_violent_crime = df["ViolentCrimesPerPop"].median()
standard_deviation_violent_crime = df["ViolentCrimesPerPop"].std()
maximum_violent_crime = df["ViolentCrimesPerPop"].max()
minimum_violent_crime = df["ViolentCrimesPerPop"].min()

# Print statements for the following statistical category
print(f"The mean for violent crimes per population is: {average_violent_crime:.2f}")
print(f"The median for violent crimes per population is: {median_violent_crime:.2f}")
print(f"The standard deviation crimes per population is: {standard_deviation_violent_crime:.2f}")
print(f"The maximum violent crime value per population is: {maximum_violent_crime}")
print(f"The minimum violent crime value per population is: {minimum_violent_crime}")

# The distribution between the mean and median is right skewed because the mean > median

# If there are extreme values (very large or very small), the mean would be more affected because its calculation requires summing every data point
