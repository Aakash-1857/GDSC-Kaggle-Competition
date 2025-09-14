#!/usr/bin/env python
# coding: utf-8

# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


# In[4]:


plt.rcParams['figure.figsize'] = (8, 5)      
plt.rcParams['axes.titlesize'] = 14        
plt.rcParams['axes.labelsize'] = 12        
plt.rcParams['xtick.labelsize'] = 10        
plt.rcParams['ytick.labelsize'] = 10       
plt.rcParams['figure.dpi'] = 120       
plt.rcParams['axes.grid'] = True           

sns.set_style("whitegrid")   
sns.set_palette("muted")   

import warnings
warnings.filterwarnings('ignore')


# In[5]:


data = pd.read_csv("data.csv")


# In[6]:


rename = {}
for idx,col in enumerate(data.columns[:47],start=1):
    rename.update({col:f"F{idx}"})
rename.update({'CORRUCYSTIC_DENSITY':'target'})
data = data.rename(columns = rename)
data  = data.dropna(subset=['target'])


# In[7]:


data


# In[8]:


missing_df = pd.DataFrame({
    'Column': list(data.columns[:-1]),
    'MissingCount': [data[x].isnull().sum() for x in list(data.columns[:-1])],
    'MissingPercentage': [f"{data[x].isnull().sum()/len(data) * 100:.1f}%" for x in list(data.columns[:-1])]
})


# In[9]:


missing_df


# In[10]:


import missingno as msno


# In[11]:


msno.matrix(data)


# In[12]:


msno.bar(data)


# In[13]:


msno.heatmap(data)


# ### We hence conclude no correlation in missingness or any missing pattern

# ### Feature Engineering: PolynomialFeatures

# In[14]:


from sklearn.preprocessing import PolynomialFeatures


# In[15]:


input_cols = data.columns[:-1]
target_col = data.columns[-1]


# In[16]:


len(data.select_dtypes(include='number').columns)


# In[17]:


len(input_cols)


# In[18]:


non_numeric_cols = data.select_dtypes(exclude='number').columns
print(non_numeric_cols)


# In[19]:


data['F15'].value_counts()


# In[20]:


data['F23'].value_counts()


# In[21]:


data.info()


# ### To keep things simple, lets drop F15,F23,F25 for now, we will come back if model performance is not satisfactory without them

# In[22]:


data.drop(columns=['F15','F23','F25'],inplace=True)


# In[23]:


data


# In[24]:


input_cols = data.columns[:-1]
target_col = data.columns[-1]


# ### Dumb model

# In[25]:


get_ipython().run_line_magic('pinfo', 'np.full')


# In[26]:


np.full((5,1),np.mean(data['target']))


# In[27]:


class DumbModel:
    def __init__(self):
        self.val = 0
        return None
    def fit(self,X,y):
        return "MODEL FITTED SUCCESSFULLY"
    def predict(self,X):
        return np.full((len(X),1),np.mean(data['target']))
    


# In[28]:


model = DumbModel()


# #### test train split

# In[29]:


from sklearn.model_selection import train_test_split
X_train, X_val, y_train, y_val = train_test_split(data[input_cols],data[target_col],test_size=0.33,random_state=42)


# In[30]:


preds = model.predict(X_val)


# In[31]:


len(preds)


# In[32]:


from sklearn.metrics import root_mean_squared_error
rmse = root_mean_squared_error(preds,y_val)


# In[33]:


rmse


# In[34]:


sns.histplot(data = data,x='target',kde=True)


# In[52]:


def nrmse(preds,true):
    return root_mean_squared_error(preds,true)/(data.target.max() - data.target.min())*100


# In[53]:


nrmse(preds,y_val)


# In[37]:


def create_submission(
    predictions,
    file_name = "submission.csv",
    id_column = "LOCAL_ID",
    target_column="CORRUCYSTIC_DENSITY"
):
    """
    Creates a minimalistic submission CSV file from model predictions.

    Args:
        predictions: The model's predictions (e.g., list, numpy array).
        test_df: The test dataframe containing the id_column.
        id_column: The name of the identifier column (e.g., 'PassengerId').
        target_column: The desired name for the prediction column (e.g., 'Survived').
        file_name (optional): The name for the output CSV file.
    """
    # --- DataFrame Creation and File Generation ---
    # Directly create the submission DataFrame and save it.
    # The `index=False` argument is crucial for most competition platforms.
    pd.DataFrame({
        id_column: range(23333),
        target_column: predictions
    }).to_csv(file_name, index=False)

    print(f"✅ Submission file '{file_name}' created successfully.")


# ### EVEN a dumb model isn't too bad it gives 19% error, then our official model should be really good and MUST reduce it to <5% 

# ## Imputation

# In[38]:


sns.histplot(data = data, x='F1',kde=True)


# In[42]:


data['F1'].std()


# In[43]:


sns.boxplot(data=data,x='F1',showmeans=True)


# In[46]:


data.skew()


# In[47]:


from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy="mean")
X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns = X_train.columns
)
X_val = pd.DataFrame(
    imputer.fit_transform(X_val),
    columns = X_val.columns
)


# ### Baseline model

# In[48]:


from sklearn.linear_model import LinearRegression
model = LinearRegression(n_jobs=-1)


# In[49]:


model.fit(X_train,y_train)


# In[50]:


preds = model.predict(X_val)


# In[54]:


nrmse(preds,y_val)


# ### Unfortunately our Baseline linear regression model is no better than dumb model 

# In[55]:


from sklearn.linear_model import Ridge
get_ipython().run_line_magic('pinfo', 'Ridge')


# In[57]:


model = Ridge(random_state=42).fit(X_train,y_train)
preds = model.predict(X_val)
nrmse(preds,y_val)


# In[58]:


get_ipython().run_line_magic('pinfo', 'sns.lineplot')


# In[61]:


sample = [0.001,0.01,0.1,1,10,100]
score = []
for i in sample:
    model = Ridge(alpha = i,random_state=42).fit(X_train,y_train)
    score.append(nrmse(model.predict(X_val),y_val))
sns.lineplot(x=sample,y=score,palette='cividis')
plt.xlabel('Alpha')
plt.ylabel('NRMSE')


# In[62]:


from sklearn.preprocessing import PolynomialFeatures


# In[63]:


poly = PolynomialFeatures(degree=2)


# In[64]:


X_poly = poly.fit_transform(X_train)


# In[66]:


len(X_train)


# In[67]:


len(X_poly)


# In[65]:


X_poly


# In[73]:


poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train) # Use .fit_transform() here

# 2. Train your model on the transformed TRAINING data.
model = Ridge(random_state=42).fit(X_train_poly, y_train)

# 3. Apply the SAME transformation to your VALIDATION data.
X_val_poly = poly.transform(X_val) # <-- CORRECT: Use .transform() on X_val

# 4. Now, make predictions and evaluate.
predictions = model.predict(X_val_poly)
score = nrmse(predictions, y_val)

print(f"Validation NRMSE: {score}")


# In[74]:


X_poly.shape


# In[75]:


X_val_poly.shape


# In[76]:


from sklearn.linear_model import Lasso
get_ipython().run_line_magic('pinfo', 'Lasso')


# In[77]:


model = Lasso(random_state=42).fit(X_train,y_train)
nrmse(model.predict(X_val),y_val)


# In[79]:


sample = [0.001,0.01,0.1,1,10,100,500]
score = []
for i in sample:
    model = Lasso(alpha = i,random_state=42).fit(X_train,y_train)
    score.append(nrmse(model.predict(X_val),y_val))
sns.lineplot(x=sample,y=score,palette='cividis')
plt.xlabel('Alpha')
plt.ylabel('NRMSE')
plt.title("Lasso Regression Alpha parameter")


# In[80]:


model = Lasso(random_state=42).fit(X_train_poly, y_train)
predictions = model.predict(X_val_poly)
score = nrmse(predictions, y_val)
print(f"Validation NRMSE: {score}")


# In[81]:


from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV


# In[82]:


pipeline = Pipeline([
    ('scaler',StandardScaler()),
    ('poly',PolynomialFeatures(include_bias=False)),
    ('model',Ridge(random_state=42))
])


# In[83]:


param_grid={
    'poly__degree':[1,2,3,4],
    'model__alpha':[0.01,0.1,1.0,10.0,100.0]
}


# In[ ]:


get_ipython().run_cell_magic('time', '', "search = GridSearchCV(pipeline,param_grid,cv=5,scoring='r2',n_jobs=-1,verbose=1)\nsearch.fit(X_train,y_\n")

