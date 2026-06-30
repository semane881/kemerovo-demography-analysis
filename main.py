import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

data = {
    'year': [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024],
    'population': [553076, 556382, 558973, 560160, 559912, 558627, 556713, 554821, 552842, 551032],
    'births': [7892, 7954, 7521, 7112, 6843, 6512, 6321, 5998, 5876, 5712],
    'deaths': [7124, 7012, 7089, 7241, 7398, 8012, 8423, 8156, 7987, 7845]
}
df = pd.DataFrame(data)

df['avg_population'] = (df['population'] + df['population'].shift(-1)) / 2
df.loc[9, 'avg_population'] = df.loc[9, 'population'] * 0.995

df['birth_rate'] = df['births'] / df['avg_population'] * 1000
df['death_rate'] = df['deaths'] / df['avg_population'] * 1000
df['natural_increase'] = df['birth_rate'] - df['death_rate']

print("Коэффициенты рождаемости, смертности и естественного прироста")
print(df[['year', 'birth_rate', 'death_rate', 'natural_increase']].round(1).to_string(index=False))

plt.figure(figsize=(10, 5))
plt.plot(df['year'], df['population'], marker='o', linewidth=2)
plt.title('Динамика численности населения г. Кемерово')
plt.xlabel('Год')
plt.ylabel('Численность, чел.')
plt.grid(True, alpha=0.3)
plt.savefig('kemerovo_population.png', dpi=150)

plt.figure(figsize=(10, 5))
plt.plot(df['year'], df['birth_rate'], marker='s', label='Рождаемость')
plt.plot(df['year'], df['death_rate'], marker='^', label='Смертность')
plt.title('Коэффициенты рождаемости и смертности')
plt.xlabel('Год')
plt.ylabel('На 1000 человек')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('kemerovo_rates.png', dpi=150)

df_recent = df[df['year'] >= 2020].copy()
df_recent['t'] = df_recent['year'] - 2019

X = sm.add_constant(df_recent['t'])
model = sm.OLS(df_recent['population'], X).fit()
print(model.summary())

future_years = [2025, 2026, 2027]
future_t = [y - 2019 for y in future_years]
future_X = sm.add_constant(future_t)
forecast = model.predict(future_X)
conf_int = model.get_prediction(future_X).conf_int()

print("\nПрогноз численности населения")
for i, year in enumerate(future_years):
    print(f"{year}: {forecast[i]:.0f} чел. (ДИ: {conf_int[i,0]:.0f} - {conf_int[i,1]:.0f})")

plt.figure(figsize=(10, 5))
plt.plot(df['year'], df['population'], 'o-', label='Фактические данные')
plt.plot(future_years, forecast, 's--', label='Прогноз')
plt.fill_between(future_years, conf_int[:,0], conf_int[:,1], alpha=0.2, label='95% ДИ')
plt.title('Прогноз численности населения г. Кемерово до 2027 г.')
plt.xlabel('Год')
plt.ylabel('Численность, чел.')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('kemerovo_forecast.png', dpi=150)
plt.show()