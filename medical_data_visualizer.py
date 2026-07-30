import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1
df = pd.read_csv('medical_examination.csv')

# 2
bmi = df['weight'] / ((df['height'] / 100) ** 2) 
df['overweight'] = (bmi > 25).astype(int)

# 3
df['cholesterol'] = (df['cholesterol'] > 1).astype(int) 
df['gluc'] = (df['gluc'] > 1).astype(int)


# 4
def draw_cat_plot():
    # 5
    df_cat = pd.melt(
        df,
        id_vars=['cardio'],
        value_vars=[
            'cholesterol',
            'gluc',
            'smoke',
            'alco',
            'active',
            'overweight'
        ]
    )


    # 6
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index()
    # reset index turns index into the default 0,1,2..
    # call it after size() to turn the Series format returned data to a DataFrame

    # 7
    df_cat = df_cat.rename(columns={0: 'total'})
    # renames a column called 0 to total


    # 8
    fig = sns.catplot(
        data=df_cat,
        x='variable', # after the melt, the 'value_vars' become one col under the name 'variable'
        y='total',
        hue='value', # after the melt, the '0,1 of each field' become one col under the name 'value'
        col='cardio',
        kind='bar'
    )


    # 9
    fig.savefig('catplot.png')
    # Returning fig.fig allows the test suite to access the underlying matplotlib figure
    return fig.fig


# 10
def draw_heat_map():
    # 11
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12
    corr = df_heat.corr()

    # 13
    mask = np.triu(np.ones_like(corr, dtype=bool))
    # triu stands for triangular upper


    # 14
    fig, ax = plt.subplots(figsize=(12, 10))

    # 15
    sns.heatmap(
        corr,
        mask=mask, # hide the 'mask' we defined above
        annot=True, # annot stands for annotation, It tells Seaborn to write the actual correlation values inside each square
        fmt=".1f",
        ax=ax
    )

    # even though half the data was masked, we do not lose any info
    # for example : (weight corr height) and (height corr weight) are the same, hide one of them is fine
    # think of the upper-right and lower-left traingle as mirror images

    # 16
    fig.savefig('heatmap.png')
    return fig