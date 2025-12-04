import pandas as pd
import numpy as np
from tabulate import tabulate
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns
from sklearn.datasets import load_diabetes
from mpl_toolkits.mplot3d import Axes3D


diabetes = load_diabetes() 
print(dir(diabetes))  # --> ['DESCR', 'data', 'data_filename', 'data_module', 'feature_names', 'frame', 'target', 'target_filename']
print("\n"+"="*100+"\n") 

print("Diabetes feature names:\n")  # ['age', 'sex', 'bmi', 'bp', 's1', 's2', 's3', 's4', 's5', 's6']

print(type(diabetes.feature_names))
for i , name in enumerate(diabetes.feature_names, 1): 
    print(f"{i}:   {name}") 
print("\n"+"="*100+"\n") 

if hasattr(diabetes,'DESCR'):
    desc = diabetes.DESCR.split('\n') 
    for i , note in enumerate(desc, 1):
        print(f"{i}:    {note}") 
        # data normal sazi shode:   har adad dar setun taghsim bar jazr majmu morabat setun ha 
print("\n"+"="*100+"\n") 


# ......create DataFrame........
df = pd.DataFrame(diabetes.data, columns=[diabetes.feature_names]) 
print(df.info()) 
print("\n"+"="*100+"\n") 
print(df.describe().T)
print("\n"+"="*100+"\n") 



#........Z_Score normalyz.........

X = diabetes.data  


X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)
X_normalized = (X - X_mean) / X_std


df_normalized = pd.DataFrame(X_normalized, columns=diabetes.feature_names)

print("DataFrame normalized:\n")
print(tabulate(df_normalized.describe().T[['mean','std']], headers='keys', tablefmt='fancy_grid')) 

#============Covariance Matrix===================
cov_matrix = np.cov(X_normalized, rowvar=False)


rank_cov = np.linalg.matrix_rank(cov_matrix)
n_features = cov_matrix.shape[0]


fig = plt.figure(figsize=(10, 8))


ax1 = fig.add_subplot(121)  
im = ax1.imshow(cov_matrix, cmap='viridis')
plt.colorbar(im, ax=ax1)
ax1.set_title(f'Covariance Matrix Rank: {rank_cov}/{n_features}', fontsize=14, pad=20)
ax1.set_xlabel('Feature i')
ax1.set_ylabel('Feature j')


ax2 = fig.add_subplot(122, projection='3d')  

x = np.arange(cov_matrix.shape[0])
y = np.arange(cov_matrix.shape[1])
X, Y = np.meshgrid(x, y)

surf = ax2.plot_surface(X, Y, cov_matrix, 
                       cmap='viridis',
                       edgecolor='black',
                       alpha=0.8)

plt.colorbar(surf, ax=ax2, shrink=0.5, label='Covariance')
ax2.set_title('3D View (surface plot)')
ax2.set_xlabel('Feature i')
ax2.set_ylabel('Feature j')
ax2.set_zlabel('Covariance Value')


ax2.view_init(elev=30, azim=45)  

plt.tight_layout()
plt.show()


variances = np.diag(cov_matrix)
print("variance of each feature:")
for name, var in zip(diabetes.feature_names, variances):
    print(f"{name}: {var:.4f}")
print("\n"+"="*100+"\n") 


#============PCA===================
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix) # --> cov_matrix * eigenvector = eigenvalue * eigenvector

sorted_indices = np.argsort(eigenvalues)[::-1] 

sorted_eigenvalues= eigenvalues[sorted_indices]
sorted_eigenvectors =eigenvectors[sorted_indices]

print("sorted eigenvalues:")
for i, value in enumerate(sorted_eigenvalues, 1):
    print(f"{i}: {value}")
print("\n"+"="*100+"\n") 

total_variance = np.sum(sorted_eigenvalues) 
var_ratio = (sorted_eigenvalues/total_variance)
print("variance ratios:") 
for i, var in enumerate(var_ratio, 1):
    print(f"{i}: {var*100:.2f}%")
print("\n"+"="*100+"\n") 


cumulative_var = np.cumsum(var_ratio)
n_components_70 = np.argmax(cumulative_var >= 0.7) + 1
print(f"number of component 70%:{n_components_70}")
n_components_60 = np.argmax(cumulative_var >= 0.6) + 1
print(f"number of component 60%:{n_components_60}")
print("\n"+"="*100+"\n") 



plt.figure(figsize=(15, 6))


plt.subplot(1, 2, 1)
plt.plot(range(1, 11), sorted_eigenvalues, 'o-', color='darkblue',markerfacecolor='red')

plt.xlabel('Principal Component')
plt.ylabel('Eigenvalue')
plt.title('Scree Plot: Eigenvalues Descending')

for i, val in enumerate(sorted_eigenvalues, 1):
    plt.text(i, val + 0.05, f'{val:.2f}', 
             ha='center', 
             bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

plt.axhline(y=1.0, color='green', linestyle=':', label='Eigenvalue > 1 (Kaiser rule)')
plt.legend()


plt.subplot(1, 2, 2)
plt.plot(range(1, 11), cumulative_var, 'o-', linewidth=2, markersize=8)
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('Cumulative Explained Variance')
plt.grid(True, alpha=0.3)


plt.legend()

for i, (x, y) in enumerate(zip(range(1, 11), cumulative_var), 1):
    plt.text(x, y + 0.02, f'{y:.1%}', ha='center', fontsize=9)

plt.tight_layout()
plt.show()


#=====================PC1,PC2,PC3==================
X_pca_3d = X_normalized @ sorted_eigenvectors[:, :3]  # dade ha az 10 miran be 3 --->  (3*3)


print(f" PCA: {X_normalized.shape}")  
print(f" PCA: {X_pca_3d.shape}")      

fig = plt.figure(figsize=(14, 12))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(X_pca_3d[:, 0], 
                     X_pca_3d[:, 1], 
                     X_pca_3d[:, 2],
                     c=X_pca_3d[:, 0], 
                     cmap='viridis',
                     alpha=0.7,
                     s=30,
                     edgecolors='black',
                     linewidth=0.3)


colors = ['red', 'blue', 'green']
labels = ['PC1', 'PC2', 'PC3']

for i in range(3):
    
    start = [0, 0, 0]
    
    end = [0, 0, 0]
    end[i] = sorted_eigenvalues[i] * 1.5  
    
    ax.quiver(start[0], start[1], start[2],
              end[0], end[1], end[2],
              color=colors[i],
              arrow_length_ratio=0.1,
              linewidth=3,
              label=f'{labels[i]} (={sorted_eigenvalues[i]:.2f})')

ax.set_xlabel(f'PC1 ({var_ratio[0]:.1%} variance)', fontsize=11)
ax.set_ylabel(f'PC2 ({var_ratio[1]:.1%} variance)', fontsize=11)
ax.set_zlabel(f'PC3 ({var_ratio[2]:.1%} variance)', fontsize=11)
ax.set_title('10D ? 3D Reduction using PCA\n(Data Projected onto First 3 Principal Components)', fontsize=14)
ax.legend(loc='upper left')


cbar = fig.colorbar(scatter, ax=ax, shrink=0.5, aspect=20)
cbar.set_label('PC1 Value', fontsize=11)


ax.view_init(elev=25, azim=45)

plt.tight_layout()
plt.show()





print("ANALYSIS OF PCA LOADINGS")
print("="*50)


loadings = sorted_eigenvectors[:, :3]

for pc_idx in range(3):
    print(f"\nPC{pc_idx+1} Loadings (={sorted_eigenvalues[pc_idx]:.3f}):")
    print("-"*40)
    
    
    sorted_idx = np.argsort(np.abs(loadings[:, pc_idx]))[::-1]  # (3*10)
    
    for i in sorted_idx[:5]: 

        feature = diabetes.feature_names[i]
        loading_val = loadings[i, pc_idx]
        print(f"  {feature:10s}: {loading_val:7.4f} ({'POSITIVE' if loading_val>0 else 'NEGATIVE'})")


print("\n"+"="*50)
print("INTERPRETATION:")
print("-"*50)


top_pc1 = np.argsort(np.abs(loadings[:, 0]))[::-1][:3]
print(f"PC1:")
for idx in top_pc1:
    sign = "+" if loadings[idx, 0] > 0 else "-"
    print(f"  {sign} {diabetes.feature_names[idx]}")


top_pc2 = np.argsort(np.abs(loadings[:, 1]))[::-1][:3]
print(f"\nPC2:")
for idx in top_pc2:
    sign = "+" if loadings[idx, 1] > 0 else "-"
    print(f"  {sign} {diabetes.feature_names[idx]}")


#################################################################
feat1, feat2 = 2, 3

plt.figure(figsize=(12, 10))

plt.scatter(X_normalized[:, feat1], X_normalized[:, feat2],
            c='gray', edgecolors='black', label='Data points')


colors = ['red', 'blue', 'green']
labels = ['PC1', 'PC2', 'PC3']

for i in range(3):  

    dx = sorted_eigenvectors[feat1, i] * sorted_eigenvalues[i] * 2
    dy = sorted_eigenvectors[feat2, i] * sorted_eigenvalues[i] * 2
    

    length = np.sqrt(dx**2 + dy**2)
    
    plt.quiver(0, 0, dx, dy,color=colors[i], angles='xy', scale_units='xy',
              scale=1,label=f'{labels[i]}: ={sorted_eigenvalues[i]:.2f}, L={length:.2f}')

plt.xlabel(f'{diabetes.feature_names[feat1]} (standardized)', fontsize=12)
plt.ylabel(f'{diabetes.feature_names[feat2]} (standardized)', fontsize=12)
plt.title('Data with PCA Eigenvectors Scaled by Eigenvalues\n(Larger = More Important Direction)', fontsize=14)
plt.axhline(y=0, color='k', alpha=0.3, linestyle='--')
plt.axvline(x=0, color='k', alpha=0.3, linestyle='--')
plt.legend(loc='upper left', fontsize=10)
plt.grid(True, alpha=0.3)
plt.axis('equal')


plt.xlim(-4, 4)
plt.ylim(-4, 4)

plt.tight_layout()
plt.show()

######################################################################
plt.figure(figsize=(16, 6))


time = np.arange(len(X_pca_3d))  
time_short = time[:150]

colors = ['red', 'green', 'blue']  

for i in range(3):
    signal = X_pca_3d[:150, i]
    signal_normalized = (signal - np.mean(signal)) / np.std(signal)
    
    plt.plot(time_short, signal_normalized, 
             color=colors[i], 
             linewidth=1.2,
             alpha=0.8,
             label=f'PC{i+1}')
    
    plt.fill_between(time_short, signal_normalized, 
                     alpha=0.15, color=colors[i])

plt.xlabel('Patient Index', fontsize=11)
plt.ylabel('Standardized Component Value', fontsize=11)
plt.title('PCA Components as Multi-channel Signal (First 150 Patients)', fontsize=13)
plt.grid(True, alpha=0.2, linestyle=':')

plt.axhline(y=0, color='black', alpha=0.4, linewidth=0.7)
plt.axhline(y=1, color='gray', alpha=0.3, linewidth=0.5, linestyle='--')
plt.axhline(y=-1, color='gray', alpha=0.3, linewidth=0.5, linestyle='--')

plt.legend(loc='upper right')
plt.tight_layout()
plt.show()


##################################################################################
plt.figure(figsize=(10, 10))


loadings = sorted_eigenvectors[:, :2]


circle = plt.Circle((0, 0), 1, fill=False, color='blue', linestyle='--', alpha=0.3)
plt.gca().add_patch(circle)


for i in range(len(diabetes.feature_names)):
    plt.arrow(0, 0, loadings[i, 0], loadings[i, 1],
              head_width=0.03, head_length=0.03, fc='red', ec='red', alpha=0.7)
    
    plt.text(loadings[i, 0]*1.1, loadings[i, 1]*1.1,
             diabetes.feature_names[i],
             fontsize=10, ha='center', va='center',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))

plt.xlabel(f'PC1 ({var_ratio[0]:.1%} variance)')
plt.ylabel(f'PC2 ({var_ratio[1]:.1%} variance)')
plt.title('PCA Loading Plot (Variable Contributions)')
plt.axhline(y=0, color='gray', alpha=0.5, linestyle='-')
plt.axvline(x=0, color='gray', alpha=0.5, linestyle='-')
plt.grid(True, alpha=0.3)
plt.axis('equal')
plt.xlim(-1.2, 1.2)
plt.ylim(-1.2, 1.2)

plt.tight_layout()
plt.show()