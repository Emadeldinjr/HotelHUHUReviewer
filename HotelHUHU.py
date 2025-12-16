import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn import linear_model
from sklearn import metrics
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from scipy.stats import spearmanr
from scipy.stats import kendalltau


#Skip Warnings
warnings.filterwarnings('ignore')


#Getting Dataset
data = pd.read_csv('hotel-regression-dataset.csv')
#print(data.isna().sum())
data.dropna(axis = 0,inplace=True)
#print(data.isna().sum())
X=data.iloc[:,:16] #Features
Y=data['Reviewer_Score'] #Output


#Spliting DATA into Training & Test
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size = 0.20,shuffle=True,random_state=10)


#Handling Missing Values



#Data Types
X_train['Review_Date'] = pd.to_datetime(data['Review_Date'],infer_datetime_format=True)
X_train['Review_Day_Of_Week'] = X_train['Review_Date'].dt.dayofweek
X_train['Review_Month'] = X_train['Review_Date'].dt.month
X_train['Review_Year'] = X_train['Review_Date'].dt.year
#print(X_train['Review_Day_Of_Week'])
#print(X_train['Review_Month'])
#print(X_train['Review_Year'])
X_train['days_since_review'] = X_train['days_since_review'].str.replace('\D', '', regex=True)
#print(X_train['days_since_review'])
X_train['days_since_review'] = pd.to_numeric(X_train['days_since_review'])
#print(X_train['days_since_review'])
X_train = X_train.astype({'Tags':'string'})
#print(X_train["Tags"])


#Data Scaling
def featureScaling(X,a,b):
    X = np.array(X)
    Normalized_X=np.zeros((X.shape[0],X.shape[1]))
    for i in range(X.shape[1]):
        Normalized_X[:,i]=((X[:,i]-min(X[:,i]))/(max(X[:,i])-min(X[:,i])))*(b-a)+a
    return Normalized_X
X2=X_train.iloc[:,1:2]
X_train['Additional_Number_of_Scoring']= featureScaling(X2,0,1)
X3=X_train.iloc[:,7:8]
X_train['Review_Total_Negative_Word_Counts']= featureScaling(X3,0,1)
X4=X_train.iloc[:,8:9]
X_train['Total_Number_of_Reviews']= featureScaling(X4,0,1)
X5=X_train.iloc[:,10:11]
X_train['Review_Total_Positive_Word_Counts']= featureScaling(X5,0,1)
X6=X_train.iloc[:,11:12]
X_train['Total_Number_of_Reviews_Reviewer_Has_Given']= featureScaling(X6,0,1)
X7=X_train.iloc[:,13:14]
X_train['days_since_review']= featureScaling(X7,0,1)
X8=X_train.iloc[:,14:15]
X_train['lat']= featureScaling(X8,0,1)
X9=X_train.iloc[:,15:16]
X_train['lng']= featureScaling(X9,-1,1)
#print(X_train['Additional_Number_of_Scoring'])
#print(X_train['Review_Total_Negative_Word_Counts'])
#print(X_train['Total_Number_of_Reviews'])
#print(X_train['Review_Total_Positive_Word_Counts'])
#print(X_train['Total_Number_of_Reviews_Reviewer_Has_Given'])
#print(X_train['days_since_review'])
#print(X_train['lat'])
#print(X_train['lng'])
###################################################################################


X_train['Tags']=X_train['Tags'].str.replace("[", "")
X_train['Tags']=X_train['Tags'].str.replace("]", "")
X_train['Tags']=X_train['Tags'].str.replace("'", "")

X_train[['Tags','Submitted']] = X_train['Tags'].str.split("Submitted", expand=True)
X_train['Submitted'].fillna('Offline',inplace=True)
#print(X_train['Submitted'])

X_train[['Tags','Stayed']]=X_train['Tags'].str.split("Stayed",expand=True)
X_train['Stayed'].fillna('NotMentioned',inplace=True)
#print(X_train['Stayed'])

list1=[]
tags = X_train['Tags']
tags = tags.str.strip(", ")
X_train['Tags'] = tags
for i in X_train['Tags']:
    list0 = []
    list0=i.split(",")
    list1.append(list0[-1])
X_train["new"] = list1

list2=[]
for j in X_train['new']:
    if j.find("trip") != -1:
        list2.append('NotMentioned')
    elif j.find("pet") != -1:
        list2.append('NotMentioned')
    elif j.find("Couple") != -1:
        list2.append('NotMentioned')
    elif j.find("Solo traveler") != -1:
        list2.append('NotMentioned')
    elif j.find("Group") != -1:
        list2.append('NotMentioned')
    elif j.find("Family with older children") != -1:
        list2.append('NotMentioned')
    elif j.find("Family with young children") != -1:
        list2.append('NotMentioned')
    else:
        list2.append(j)

X_train["Room_type"] = list2
#print(X_train["Room_type"])

pet_list = []
for i in X_train['Tags']:
    if i.find("pet") != -1:
        pet_list.append("With")
    else:
        pet_list.append("WithOut")
X_train["Pets"] = pet_list
#print(X_train['Pets'])

trip_list = []
for i in X_train['Tags']:
    if i.find("Leisure trip") != -1:
        trip_list.append("Leisure trip")
    elif i.find("Business trip")!=-1:
        trip_list.append("Business trip")
    else:
        trip_list.append("'NotMentioned'")

X_train["Trip_type"] = trip_list
#print(X_train['Trip_type'])

people_list = []
for i in X_train['Tags']:
    if i.find("Couple") != -1:
        people_list.append("Couple")
    elif i.find("Solo traveler") != -1:
        people_list.append("Solo traveler")
    elif i.find("Group") != -1:
        people_list.append("group")
    elif i.find("Family with older children") != -1:
        people_list.append("Family with older children")
    elif i.find("Family with young children") != -1:
        people_list.append("Family with young children")
    else:
        people_list.append("'NotMentioned'")

X_train["People_Count"] = people_list
#print(X_train['People_Count'])
X_train.drop(['Review_Date', 'Tags', 'new'], axis=1, inplace = True)
#print(X_train.isna().sum())
#print(X_train.columns)


#Encoding

##Label
lbl = LabelEncoder()
lbl.fit(list(X_train['Hotel_Address'].values))
X_train['Hotel_Address'] = lbl.transform(list(X_train['Hotel_Address'].values))
lbl.fit(list(X_train['Hotel_Name'].values))
X_train['Hotel_Name'] = lbl.transform(list(X_train['Hotel_Name'].values))
lbl.fit(list(X_train['Reviewer_Nationality'].values))
X_train['Reviewer_Nationality'] = lbl.transform(list(X_train['Reviewer_Nationality'].values))
lbl.fit(list(X_train['Stayed'].values))
X_train['Stayed'] = lbl.transform(list(X_train['Stayed'].values))
lbl.fit(list(X_train['Room_type'].values))
X_train['Room_type'] = lbl.transform(list(X_train['Room_type'].values))
lbl.fit(list(X_train['People_Count'].values))
X_train['People_Count'] = lbl.transform(list(X_train['People_Count'].values))

##One_Hot
one_hot_encoded_data = pd.get_dummies(X_train, columns = ['Submitted', 'Pets','Trip_type'])
X_train = pd.concat([X_train, one_hot_encoded_data], axis=1)
#print(X_train.columns)

X_train.drop(['Submitted','Pets','Trip_type'],axis=1,inplace=True)
X_train = X_train.loc[:, ~X_train.columns.duplicated()]


#feature selection(pearson's):
df_join = X_train.join(y_train)
#Get the correlation between the features
corr = df_join.corr()
#print(corr)
#Top 50% Correlation training features with the Value
top_feature = corr.index[abs(corr['Reviewer_Score'])>0.1]
#Correlation plot
plt.subplots(figsize=(12, 8))
top_corr = df_join[top_feature].corr()
sns.heatmap(top_corr, annot=True)
plt.show()
top_feature = top_feature.delete(-1)
X_train = X_train[top_feature]
###########################################################################
X_train_val, X_test_val, y_train_val, y_test_val = train_test_split(X_train, y_train, test_size = 0.20,shuffle=True,random_state=10)
#print(X_train_val)
cls = linear_model.LinearRegression()
cls.fit(X_train_val,y_train_val)
prediction= cls.predict(X_test_val)

print('Co-efficient of linear regression',cls.coef_)
print('Intercept of linear regression model',cls.intercept_)
print('Mean Square Error', metrics.mean_squared_error(y_test_val, prediction))
################################################################################
poly_features = PolynomialFeatures(degree=3)
X_train_poly = poly_features.fit_transform(X_train_val)
poly_model = linear_model.LinearRegression()
poly_model.fit(X_train_poly, y_train_val)
y_train_predicted = poly_model.predict(X_train_poly)
ypred=poly_model.predict(poly_features.transform(X_test_val))
prediction1 = poly_model.predict(poly_features.fit_transform(X_test_val))
print('Co-efficient of linear regression',poly_model.coef_)
print('Intercept of linear regression model',poly_model.intercept_)
print('Mean Square Error', metrics.mean_squared_error(y_test_val, prediction1))

#true_player_value=np.asarray(y_test_val)[0]
#predicted_player_value=prediction[0]
#print('True value for the first player in the test set in millions is : ' + str(true_player_value))
#print('Predicted value for the first player in the test set in millions is : ' + str(predicted_player_value))
##########################################################################
#Model
lr = linear_model.LinearRegression()

#Fit model
lr.fit(X_train_val, y_train_val)

#predict
prediction = lr.predict(X_test_val)

#actual
actual = y_test_val

train_score_lr = lr.score(X_train_val, y_train_val)
test_score_lr = lr.score(X_test_val, y_test_val)

print("The train score for lr model is {}".format(train_score_lr))
print("The test score for lr model is {}".format(test_score_lr))


#Ridge Regression Model
ridgeReg = linear_model.Ridge(alpha=10)

ridgeReg.fit(X_train_val,y_train_val)

#train and test scorefor ridge regression
train_score_ridge  = ridgeReg.score(X_train_val, y_train_val)
test_score_ridge = ridgeReg.score(X_test_val, y_test_val)

#print("\nRidge Model............................................\n")
print("The train score for ridge model is {}".format(train_score_ridge))
print("The test score for ridge model is {}".format(test_score_ridge))

