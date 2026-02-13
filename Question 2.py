import pandas as pd
import matplotlib.pyplot as plt

# Loads the dataset
df = pd.read_csv("crime1.csv")

# Histogram
plt.hist(df["ViolentCrimesPerPop"], bins=20)
plt.title("Distribution of Violent Crimes Per Population")
plt.xlabel("Violent Crimes Per Population")
plt.ylabel("Frequency")
plt.show()

# Box Plot
plt.figure()
plt.boxplot("ViolentCrimesPerPop")
plt.title("Box Plot of Violent Crimes Per Population")
plt.xlabel("Violent Crimes Per Population")
plt.ylabel("Values")
plt.show()

# Explanation

# The histogram shows how the values of ViolentCrimesPerPop are distributed
# Across different frequency ranges. It allows us to see whether the data
# Is evenly spread, clustered around certain values, or skewed to one side.
# The box plot shows the median value as the line inside the box, which represents the middle of the data set.
# The length of the box represents the interquartile range, displaying how spread out the middle 50% of the data values are.
# IF there are points plotted outside the whiskers, this suggests the presence of potential outliers in the dataset. 

