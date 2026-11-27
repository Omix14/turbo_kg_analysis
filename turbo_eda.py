import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('turbo_cars.csv')

# удалил мусор
col_delete = [
    'specs_VIN', 'specs_Гос номер', 'specs_Комплектация',
    'specs_Мощность', 'specs_Обмен', 'specs_Прочее',
    'specs_Рассрочка', 'specs_Наличие',
    'url', 'image_url', 'photos', 'published_at'  # мета — не нужны для EDA
]
df.drop(columns=col_delete, inplace=True)

# соединяем похожие
df['specs_Пробег'] = (
    df['specs_Пробег']
    .astype(str)
    .str.replace(' км', '', regex=False)
    .pipe(pd.to_numeric, errors='coerce')
)
df['specs_Пробег ( км )'] = pd.to_numeric(df['specs_Пробег ( км )'], errors='coerce')


df['Пробег'] = df['specs_Пробег'].fillna(df['specs_Пробег ( км )'])
df.drop(columns=['specs_Пробег', 'specs_Пробег ( км )'], inplace=True)


df.drop(columns='mileage_km', inplace=True)

# пропуски — ставим медиану
df['Пробег'] = df['Пробег'].fillna(df['Пробег'].median())

# обьедияем год
df['specs_Год выпуска'] = pd.to_numeric(df['specs_Год выпуска'], errors='coerce')
df['year_from_catalog']  = pd.to_numeric(df['year_from_catalog'],  errors='coerce')

df['Год'] = df['specs_Год выпуска'].fillna(df['year_from_catalog'])
df.drop(columns=['specs_Год выпуска', 'year_from_catalog'], inplace=True)

# коробку соединяем
for col in ['specs_Коробка', 'specs_Коробка передач']:
    df[col] = df[col].astype(str).str.strip().replace(['nan', 'None', ''], pd.NA)

df['Коробка'] = df['specs_Коробка'].fillna(df['specs_Коробка передач'])
df['Коробка'] = df['Коробка'].replace('АКПП', 'автомат')
df.drop(columns=['specs_Коробка', 'specs_Коробка передач'], inplace=True)

#делим двигатель



df['Объем_л'] = (
    df['specs_Двигатель']
    .str.extract(r'^(\d+[\.,]?\d*)\s+л\s')[0]
    .str.replace(',', '.', regex=False)
    .astype(float)
)
# тип топлива
df['Топливо'] = (
    df['specs_Двигатель']
    .str.extract(r'(бензин|дизель|электро|гибрид)')[0]
)

# старые колонки объёма и топлива уже были с 99% пропусков — удаляем
df.drop(columns=['specs_Объем двигателя', 'specs_Тип топлива', 'specs_Двигатель'], inplace=True)

# категории
cat_cols = [
    'specs_Кузов', 'specs_Привод', 'specs_Регион, город',
    'specs_Руль', 'specs_Состояние', 'specs_Таможня',
    'specs_Учёт', 'specs_Цвет', 'Коробка', 'Топливо'
]
df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

# проверка
print(df.isnull().sum())
print("\nФорма датасета:", df.shape)
print("Дубликаты:", df.duplicated().sum())

# одномерный анализ

# цена
print("\n=== Цена ===")
print(f"Среднее:  {df['price'].mean()} сом")
print(f"Медиана:  {df['price'].median()} сом")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

sns.histplot(df['price'] / 1_000_000, kde=True, ax=axes[0], color='steelblue')
axes[0].set_title('Распределение цен')
axes[0].set_xlabel('Цена (млн сом)')
axes[0].set_ylabel('Кол-во')

sns.boxplot(x=df['price'] / 1_000_000, ax=axes[1], color='steelblue')
axes[1].set_title('Выбросы по цене')
axes[1].set_xlabel('Цена (млн сом)')

plt.tight_layout()
plt.savefig('plot_01_price.png', dpi=120)
plt.show()

# IQR
Q1, Q3 = df['price'].quantile([0.25, 0.75])
IQR = Q3 - Q1
low, high = Q1 - 1.5*IQR, Q3 + 1.5*IQR
print(f"Выбросы цены: {((df['price'] < low) | (df['price'] > high)).sum()} шт  (>{high/1e6:.1f} млн сом)")

# выпуск
print("\n=== Год выпуска ===")
print(f"Мода:    {int(df['Год'].mode()[0])}")
print(f"Медиана: {int(df['Год'].median())}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

sns.histplot(df['Год'].dropna(), kde=True, ax=axes[0], color='coral')
axes[0].set_title('Распределение по году выпуска')
axes[0].set_xlabel('Год')

sns.boxplot(x=df['Год'], ax=axes[1], color='coral')
axes[1].set_title('Выбросы по году')

plt.tight_layout()
plt.savefig('plot_02_year.png', dpi=120)
plt.show()

# пробег
print("\n=== Пробег ===")
print(f"Среднее:  {df['Пробег'].mean():,.0f} км")
print(f"Медиана:  {df['Пробег'].median():,.0f} км")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

sns.histplot(df['Пробег'] / 1000, kde=True, ax=axes[0], color='seagreen')
axes[0].set_title('Распределение пробега')
axes[0].set_xlabel('Пробег (тыс. км)')

sns.boxplot(x=df['Пробег'] / 1000, ax=axes[1], color='seagreen')
axes[1].set_title('Выбросы по пробегу')
axes[1].set_xlabel('Пробег (тыс. км)')

plt.tight_layout()
plt.savefig('plot_03_mileage.png', dpi=120)
plt.show()

# Объем
fig, ax = plt.subplots(figsize=(10, 4))
df['Объем_л'].value_counts().sort_index().plot(kind='bar', ax=ax, color='mediumpurple')
ax.set_title('Распределение по объёму двигателя')
ax.set_xlabel('Объём (л)')
ax.set_ylabel('Кол-во')
plt.tight_layout()
plt.savefig('plot_04_engine.png', dpi=120)
plt.show()

# Топливо
fig, ax = plt.subplots(figsize=(6, 6))
df['Топливо'].value_counts().plot(
    kind='pie', autopct='%1.1f%%',
    colors=['#f4a261','#2a9d8f','#457b9d','#e76f51'], ax=ax
)
ax.set_title('Тип топлива')
ax.set_ylabel('')
plt.tight_layout()
plt.savefig('plot_05_fuel.png', dpi=120)
plt.show()

#Кузов
freq = df['specs_Кузов'].value_counts(normalize=True)
frequent = df['specs_Кузов'].value_counts()[freq >= 0.03]
rare = df['specs_Кузов'].value_counts()[freq < 0.03].sum()
plot_data = frequent.copy()
if rare > 0:
    plot_data['Другие'] = rare

fig, ax = plt.subplots(figsize=(10, 8))
plot_data.plot(kind='pie', autopct='%1.1f%%', ax=ax,
               startangle=140, colors=sns.color_palette('pastel'))
ax.set_title('Типы кузова')
ax.set_ylabel('')
plt.tight_layout()
plt.savefig('plot_06_body.png', dpi=120)
plt.show()

# Руль
df['specs_Руль'].value_counts().plot(
    kind='pie', autopct='%1.1f%%', colors=['skyblue', 'pink']
)
plt.title('Расположение руля')
plt.ylabel('')
plt.tight_layout()
plt.savefig('plot_07_wheel.png', dpi=120)
plt.show()

#коробка
fig, ax = plt.subplots(figsize=(7, 4))
df['Коробка'].value_counts().plot(kind='bar', ax=ax, color='#a8dadc')
ax.set_title('Коробка передач')
ax.set_xlabel('')
ax.set_ylabel('Кол-во')
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig('plot_08_gearbox.png', dpi=120)
plt.show()

# влияние на цену

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# год vs цена
sns.scatterplot(data=df, x='Год', y='price', alpha=0.5, ax=axes[0,0], color='steelblue')
axes[0,0].set_title('Год → Цена')
axes[0,0].set_ylabel('Цена (сом)')

# пробег vs цена
sns.scatterplot(data=df, x='Пробег', y='price', alpha=0.5, ax=axes[0,1], color='coral')
axes[0,1].set_title('Пробег → Цена')
axes[0,1].set_ylabel('Цена (сом)')

# объём vs цена
sns.scatterplot(data=df, x='Объем_л', y='price', alpha=0.5, ax=axes[0,2], color='mediumpurple')
axes[0,2].set_title('Объём двигателя → Цена')
axes[0,2].set_ylabel('Цена (сом)')

# состояние vs цена
sns.barplot(data=df, x='specs_Состояние', y='price', ax=axes[1,0], palette='plasma')
axes[1,0].set_title('Состояние → Цена')
axes[1,0].set_ylabel('Средняя цена')
print("\nСредняя цена по состоянию:")
print(df.groupby('specs_Состояние')['price'].mean().sort_values(ascending=False))

# коробка vs цена
sns.barplot(data=df, x='Коробка', y='price', ax=axes[1,1], palette='magma')
axes[1,1].set_title('Коробка → Цена')
axes[1,1].set_ylabel('Средняя цена')
plt.setp(axes[1,1].xaxis.get_majorticklabels(), rotation=30)
print("\nСредняя цена по коробке:")
print(df.groupby('Коробка')['price'].mean().sort_values(ascending=False))

# топливо vs цена
sns.barplot(data=df, x='Топливо', y='price', ax=axes[1,2], palette='viridis')
axes[1,2].set_title('Топливо → Цена')
axes[1,2].set_ylabel('Средняя цена')
print("\nСредняя цена по топливу:")
print(df.groupby('Топливо')['price'].mean().sort_values(ascending=False))

plt.tight_layout()
plt.savefig('plot_09_price_factors.png', dpi=120)
plt.show()

# корреляция

num_cols = ['price', 'Пробег', 'Год', 'Объем_л', 'photos_count']
cat_cols_corr = [
    'specs_Кузов', 'specs_Привод', 'specs_Регион, город',
    'specs_Руль', 'specs_Состояние', 'specs_Таможня',
    'specs_Учёт', 'specs_Цвет', 'Коробка', 'Топливо'
]

corr_df = df[num_cols + cat_cols_corr].copy()
for col in cat_cols_corr:
    corr_df[col] = corr_df[col].astype('category').cat.codes

corr_matrix = corr_df.corr(method='spearman')
price_corr = corr_matrix[['price']].sort_values('price', ascending=False)

plt.figure(figsize=(7, 10))
sns.heatmap(
    price_corr, annot=True, cmap='coolwarm',
    fmt='.2f', vmin=-1, vmax=1, linewidths=0.5
)
plt.title('Корреляция факторов с ценой', fontsize=13)
plt.tight_layout()
plt.savefig('plot_10_correlation.png', dpi=120)
plt.show()

print("\n=== Топ факторы по корреляции с ценой ===")
print(price_corr.drop('price').sort_values('price', ascending=False))

print("все")
print((df.isnull().sum()/len(df))*100)

print(df['Объем_л'].value_counts().sort_index())