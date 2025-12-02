import pandas as pd
import numpy as np
import plotly.express as px

df = pd.read_csv("train.csv")

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df = df.drop(['Cabin'], axis=1)

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)

fig = px.histogram(df, x='Survived', color='Survived', hover_data=df.columns)
fig.show()

fig = px.histogram(df, x='Sex', color='Survived', barmode='group', hover_data=df.columns)
fig.show()

fig = px.histogram(df, x='Pclass', color='Survived', barmode='group', hover_data=df.columns)
fig.show()

fig = px.histogram(df, x='Age', nbins=30, marginal='box', hover_data=df.columns)
fig.show()

fig = px.box(df, x='Survived', y='Age', hover_data=df.columns)
fig.show()

corr_matrix = df.corr(numeric_only=True)
fig = px.imshow(corr_matrix, text_auto=True, color_continuous_scale='RdBu_r')
fig.show()