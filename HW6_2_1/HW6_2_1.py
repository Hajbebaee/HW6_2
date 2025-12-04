import pandas as pd 
import numpy as np
from tabulate import tabulate 
from sklearn.datasets import fetch_california_housing
import matplotlib.pyplot as plt
import seaborn as sns

data = fetch_california_housing()
print(dir(data)) #['DESCR', 'data', 'feature_names', 'frame', 'target', 'target_names']
print("\n"+"="*100+"\n")

#==========Check feature names=============
print(type(data.feature_names))
print("Dataset feature names:") 
for i , name in enumerate(data.feature_names,1): 
    print(f'{i}: {name}') 
print("\n"+"="*100+"\n")

#==========Check target names===============
print(type(data.target_names)) 
for i, name in enumerate(data.target_names,1):
    print(f'{i}: {name}') 
print("\n"+"="*100+"\n")

#==========Check DESCR==============
if hasattr(data,'DESCR'):
    desc = data.DESCR.split('\n') 
    for i , note in enumerate(desc, 1):
        print(f"{i}:    {note}") 
print("\n"+"="*100+"\n")


#============Create DataFrame=============
df = pd.DataFrame(np.c_[data['data'], data['target']],
                 columns=np.append(data.feature_names,['price'])) # --> 'price' * 100 000 = real price

print("The Original DataFrame:")
print(tabulate(df.head(5).T, headers='keys', tablefmt='fancy_grid')) 
print("\n"+"="*100+"\n")

#=============Covaraince Matrix===============
cov_matrix = df.cov()
print("Covariance Matrix:")
print(tabulate(cov_matrix, headers='keys', tablefmt='fancy_grid')) 

cov_list = []
n_feature = len(df.columns) 
for i in range(n_feature):
    for j in range(i+1, n_feature):
        cov_values = cov_matrix.iloc[i,j] 
        cov_list.append((df.columns[i], df.columns[j], cov_values))

cov_df = pd.DataFrame(cov_list,columns=['feature1','feature2','covariance'])

top_positive_cov = cov_df.nlargest(3, 'covariance') 
top_negative_cov = cov_df.nsmallest(3, 'covariance')

print(f"\nTop 3 positive: \n") 
print(tabulate(top_positive_cov,headers='keys',tablefmt='fancy_grid'))
print(f"\nTop 3 negative: \n")
print(tabulate(top_negative_cov,headers='keys',tablefmt='fancy_grid'))
print("\n"+"="*200+"\n") 


sns.heatmap(cov_matrix, annot=True , fmt='.2f')
plt.title('Covariance Matrix')
plt.tight_layout()
plt.show() 


#==============Crrelation Matrix===============
corr_matrix = df.corr() 
print("Correlation Matrix") 
print(tabulate(corr_matrix, headers='keys', tablefmt='fancy_grid'))  

corr_list=[]
n_feature = len(df.columns) 
for i in range (n_feature):
    for j in range(i+1, n_feature):
        corr_value = corr_matrix.iloc[i,j] 
        corr_list.append((df.columns[i], df.columns[j], corr_value)) 

corr_df = pd.DataFrame(corr_list, columns=['feature1','feature2','correlation']) 

top_positive_corr = corr_df.nlargest(3, 'correlation') 
top_negative_corr = corr_df.nsmallest(3, 'correlation')

print(f"\nTop 3 positive: \n") 
print(tabulate(top_positive_corr,headers='keys',tablefmt='fancy_grid')) 
print(f"\nTop 3 negative: \n")
print(tabulate(top_negative_corr,headers='keys',tablefmt='fancy_grid'))


plt.subplot(1,2,1)
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, mask=mask, fmt='.2f')
plt.title("Correlation Matrix") 
 

plt.subplot(1,2,2)
corr_only_price = df.corr()[['price']] .T
sns.heatmap(corr_matrix, annot=True, fmt='.2f',
           xticklabels=corr_only_price.columns, yticklabels=['price'])
plt.title("Correlation Matrix With only 'Price'") 
plt.tight_layout() 
plt.show()

print("Correlation with only 'price':")
print(tabulate(corr_only_price, headers='keys', tablefmt='fancy_grid'))  

print("\n"+"="*200+"\n") 



#==============covarance != correlation======================
cov_threshold = 20  
corr_threshold = 0.3  

features = df.columns
found_pairs = []

for i in range(len(features)):
    for j in range(i+1, len(features)):
        cov_val = cov_matrix.iloc[i, j]
        corr_val = corr_matrix.iloc[i, j]
        
        
        if abs(cov_val) > cov_threshold and abs(corr_val) < corr_threshold:
            found_pairs.append({
                'Feature1': features[i],
                'Feature2': features[j],
                'Covariance': cov_val,
                'Correlation': corr_val
            })


if found_pairs:
    results_df = pd.DataFrame(found_pairs)
    print(tabulate(results_df, headers='keys', tablefmt='fancy_grid'))
else:
    print("No pairs found with these thresholds. Try adjusting the thresholds.")