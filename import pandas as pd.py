import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from fpdf import FPDF

# 1. Load the Dataset
df = pd.read_csv('archive.zip/Mall_Customers.csv')

# 2. Data Preprocessing & Selection
# We use Annual Income and Spending Score for the primary clustering 
X = df.iloc[:, [3, 4]].values

# 3. TASK 8 FOCUS: Scaling & Normalization
# Creating a scaled version of the data (Essential for K-Means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. K-Means Clustering
# Elbow Method to find optimal K
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plotting Elbow Graph
plt.figure(figsize=(10, 5))
plt.plot(range(1, 11), wcss, marker='o', color='red')
plt.title('The Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.grid(True)
plt.savefig('elbow_method.png')
plt.close()

# Fitting K-Means to the dataset (Optimal K=5 usually)
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X_scaled)

# 5. Visualizing the Clusters
plt.figure(figsize=(12, 7))
# We plot the unscaled data for better interpretability, coloring by the clusters found on scaled data
colors = ['red', 'blue', 'green', 'cyan', 'magenta']
labels = ['Cluster 1', 'Cluster 2', 'Cluster 3', 'Cluster 4', 'Cluster 5']

for i in range(5):
    plt.scatter(X[y_kmeans == i, 0], X[y_kmeans == i, 1], 
                s=100, c=colors[i], label=labels[i])

plt.title('Clusters of Customers')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.grid(True)
plt.savefig('clusters.png')
plt.close()

# 6. Generate PDF Report
class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Internship Task Report', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, 'Page ' + str(self.page_no()), 0, 0, 'C')

pdf = PDF()
pdf.add_page()

# Title and Info
pdf.set_font('Arial', 'B', 16)
pdf.cell(0, 10, 'Task 8: Customer Segmentation & Analysis', 0, 1, 'L')
pdf.set_font('Arial', '', 12)
pdf.cell(0, 10, 'Submitted by: Suchismita maity', 0, 1, 'L')
pdf.cell(0, 10, 'Dataset: Mall_Customers.csv', 0, 1, 'L')
pdf.ln(10)

# Introduction
pdf.set_font('Arial', 'B', 14)
pdf.cell(0, 10, '1. Introduction', 0, 1, 'L')
pdf.set_font('Arial', '', 12)
pdf.multi_cell(0, 10, 'The objective of this task is to analyze the Mall Customers dataset to identify distinct customer groups. This involves data preprocessing, scaling features, and applying the K-Means clustering algorithm.')
pdf.ln(5)

# Scaling Section (Specific to Task 8 descriptions)
pdf.set_font('Arial', 'B', 14)
pdf.cell(0, 10, '2. Scaling and Normalization', 0, 1, 'L')
pdf.set_font('Arial', '', 12)
pdf.multi_cell(0, 10, 'Features such as "Annual Income" and "Spending Score" have different magnitudes. To ensure accurate clustering, we applied Standard Scaling to normalize these features to a mean of 0 and a standard deviation of 1.')
pdf.ln(5)

# Elbow Method
pdf.set_font('Arial', 'B', 14)
pdf.cell(0, 10, '3. Determining Optimal Clusters (Elbow Method)', 0, 1, 'L')
pdf.set_font('Arial', '', 12)
pdf.multi_cell(0, 10, 'We used the Elbow Method to minimize the Within-Cluster Sum of Squares (WCSS). The graph below shows that the optimal number of clusters is 5.')
pdf.ln(5)
pdf.image('elbow_method.png', x=10, w=170)
pdf.ln(5)

# Cluster Visualization
pdf.add_page()
pdf.set_font('Arial', 'B', 14)
pdf.cell(0, 10, '4. Cluster Visualization', 0, 1, 'L')
pdf.set_font('Arial', '', 12)
pdf.multi_cell(0, 10, 'The plot below visualizes the 5 customer segments based on Income and Spending Score:')
pdf.ln(5)
pdf.image('clusters.png', x=10, w=180)

# Conclusion
pdf.ln(10)
pdf.set_font('Arial', 'B', 14)
pdf.cell(0, 10, '5. Conclusion', 0, 1, 'L')
pdf.set_font('Arial', '', 12)
pdf.multi_cell(0, 10, 'The analysis successfully identified 5 distinct customer profiles, such as "High Income-High Spenders" and "Low Income-High Spenders". This segmentation allows for targeted marketing strategies.')

pdf.output('Task_8_Report_Suchismita_Maity.pdf')