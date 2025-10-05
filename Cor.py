import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# =============================================================================
# 1. КОМПЛЕКСНА ПОПЕРЕДНЯ ОБРОБКА ДАНИХ
# =============================================================================

print("=" * 80)
print("КОРЕЛЯЦІЙНИЙ АНАЛІЗ СТАТИСТИЧНИХ ЗВ'ЯЗКІВ")
print("=" * 80)

df = pd.read_csv('Sinnoh.csv')

selected_vars = ['attack', 'defense', 'special-attack', 'speed']
data = df[selected_vars].copy()

print("\n1. КОМПЛЕКСНА ПОПЕРЕДНЯ ОБРОБКА ДАНИХ")
print("-" * 60)

print("1.1. АНАЛІЗ ПРОПУЩЕНИХ ЗНАЧЕНЬ:")
print("-" * 40)

initial_rows = len(data)
missing_before = data.isnull().sum()
total_missing_before = missing_before.sum()

print(f"Початкова кількість спостережень: {initial_rows}")
print("Пропущені значення по змінних:")
for var in selected_vars:
    print(f"  {var}: {missing_before[var]} пропущених")

if total_missing_before == 0:
    print(" Пропущених значень не виявлено")
else:
    print(f"️  Виявлено {total_missing_before} пропущених значень")

    data_clean = data.dropna()
    rows_after_missing = len(data_clean)
    removed_missing = initial_rows - rows_after_missing

    print(f"Видалено {removed_missing} рядків з пропущеними значеннями")
    print(f"Залишилось {rows_after_missing} спостережень")
    data = data_clean

print("\n1.2. АНАЛІЗ АНОМАЛЬНИХ ЗНАЧЕНЬ (ВИКИДІВ):")
print("-" * 40)


def detect_outliers_iqr(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = series[(series < lower_bound) | (series > upper_bound)]
    return outliers, lower_bound, upper_bound


print("Виявлення викидів за методом IQR:")
outliers_info = {}
total_outliers_iqr = 0

for var in selected_vars:
    outliers, lower, upper = detect_outliers_iqr(data[var])

    outliers_info[var] = {
        'iqr_outliers': outliers,
        'bounds': (lower, upper),
        'outlier_count': len(outliers)
    }

    total_outliers_iqr += len(outliers)

    print(f"  {var:16}: {len(outliers):2} викидів")
    if len(outliers) > 0:
        print(f"    Межі: [{lower:.1f}, {upper:.1f}], Викиди: {list(outliers.index)}")

if total_outliers_iqr == 0:
    print("Аномальних значень не виявлено")
else:
    print(f"  Виявлено {total_outliers_iqr} потенційних аномальних значень")


print("\n1.3. ПІДСУМКИ ПОПЕРЕДНЬОЇ ОБРОБКИ:")
print("-" * 40)

final_rows = len(data)
removed_total = initial_rows - final_rows

print(f"Початковий розмір даних: {initial_rows} спостережень")
print(f"Кінцевий розмір даних: {final_rows} спостережень")
print(f"Всього видалено: {removed_total} спостережень")

if removed_total == 0:
    print(" Всі дані пройшли перевірку якості! Обробка не потрібна.")
else:
    removal_percent = (removed_total / initial_rows) * 100
    print(f"Видалено {removal_percent:.1f}% від початкових даних")


# =============================================================================
# 2. СТАТИСТИЧНИЙ ОПИС ТА ВИЗНАЧЕННЯ МЕТОДУ АНАЛІЗУ
# =============================================================================

print("\n\n2. СТАТИСТИЧНИЙ ОПИС ТА ВИЗНАЧЕННЯ ХАРАКТЕРИСТИК СТАТИСТИЧНОГО ЗВ'ЯЗКУ")
print("-" * 60)

print("Статистичний опис скалярних змінних (після обробки):")
desc_stats = data.describe().round(2)
print(desc_stats)

print("\n\n2. ВИЗНАЧЕННЯ ХАРАКТЕРИСТИК СТАТИСТИЧНОГО ЗВ'ЯЗКУ")
print("-" * 60)

print("Результати тесту Шапіро-Вілка на нормальність розподілу:")
print("Змінна           | W-статистика | p-value  | Нормальний")
print("-" * 55)

normality_results = {}
for var in selected_vars:
    stat, p_value = stats.shapiro(data[var])
    normality_results[var] = {'statistic': stat, 'p_value': p_value, 'is_normal': p_value > 0.05}
    normal_symbol = "Так" if p_value > 0.05 else "Ні"
    print(f"{var:16} | {stat:11.4f}  | {p_value:7.4f}  |    {normal_symbol}")

# Визначення методу кореляції на основі нормальності
normal_count = sum(1 for var in selected_vars if normality_results[var]['is_normal'])
if normal_count >= 3:
    print(f"\nРЕКОМЕНДОВАНИЙ МЕТОД: Коефіцієнт кореляції Пірсона (нормальних розподілів: {normal_count}/4)")
    corr_method = 'pearson'
    corr_name = "Пірсона"
else:
    print(f"\nРЕКОМЕНДОВАНИЙ МЕТОД: Коефіцієнт кореляції Спірмена (нормальних розподілів: {normal_count}/4)")
    corr_method = 'spearman'
    corr_name = "Спірмена"

# =============================================================================
# 3. АНАЛІЗ ПАРНИХ СТАТИСТИЧНИХ ЗВ'ЯЗКІВ
# =============================================================================

print("\n\n3. АНАЛІЗ ІСТОТНОСТІ ПАРНИХ СТАТИСТИЧНИХ ЗВ'ЯЗКІВ")
print("-" * 60)

# Обчислення матриці кореляцій
if corr_method == 'pearson':
    corr_matrix = data.corr(method='pearson')
    n = len(data)
    corr_pvalues = np.zeros((len(selected_vars), len(selected_vars)))
    for i in range(len(selected_vars)):
        for j in range(len(selected_vars)):
            if i != j:
                corr_coef = corr_matrix.iloc[i, j]
                t_stat = corr_coef * np.sqrt((n - 2) / (1 - corr_coef ** 2))
                p_val = 2 * (1 - stats.t.cdf(np.abs(t_stat), n - 2))
                corr_pvalues[i, j] = p_val
else:
    corr_matrix = data.corr(method='spearman')
    corr_pvalues = np.zeros((len(selected_vars), len(selected_vars)))
    for i in range(len(selected_vars)):
        for j in range(len(selected_vars)):
            if i != j:
                corr_coef, p_val = stats.spearmanr(data[selected_vars[i]], data[selected_vars[j]])
                corr_pvalues[i, j] = p_val

corr_pvalues_df = pd.DataFrame(corr_pvalues, index=selected_vars, columns=selected_vars)

print(f"Матриця кореляцій {corr_name}:")
print(corr_matrix.round(3))

print(f"\nМатриця p-values для кореляцій {corr_name}:")
print(corr_pvalues_df.round(4))

# Формування списку парних зв'язків
print(f"\nПАРНІ СТАТИСТИЧНІ ЗВ'ЯЗКИ (коефіцієнт {corr_name}):")
print("=" * 80)

pairs = []
for i in range(len(selected_vars)):
    for j in range(i + 1, len(selected_vars)):
        corr_coef = corr_matrix.iloc[i, j]
        p_value = corr_pvalues[i, j]

        max_alpha_not_significant = p_value

        if abs(corr_coef) >= 0.7:
            strength = "дуже сильний"
        elif abs(corr_coef) >= 0.5:
            strength = "сильний"
        elif abs(corr_coef) >= 0.3:
            strength = "помірний"
        elif abs(corr_coef) >= 0.1:
            strength = "слабкий"
        else:
            strength = "дуже слабкий"

        pairs.append({
            'var1': selected_vars[i],
            'var2': selected_vars[j],
            'correlation': corr_coef,
            'p_value': p_value,
            'max_alpha_not_significant': max_alpha_not_significant,
            'significant': p_value < 0.05,
            'strength': strength
        })

# Сортування за абсолютним значенням кореляції (спадання істотності)
pairs_sorted = sorted(pairs, key=lambda x: abs(x['correlation']), reverse=True)

print("УПОРЯДКОВАНА ПОСЛІДОВНІСТЬ ПАРНИХ ЗВ'ЯЗКІВ (за спаданням істотності):")
print("№  Пари змінних           | Коеф. кор. | p-value  | Макс. α не знач. | Сила зв'язку | Знач.")
print("-" * 95)

for i, pair in enumerate(pairs_sorted, 1):
    sign_symbol = "✓" if pair['significant'] else "✗"
    pair_name = f"{pair['var1']} ↔ {pair['var2']}"
    print(
        f"{i:2} {pair_name:22} | {pair['correlation']:10.3f} | {pair['p_value']:7.4f} | {pair['max_alpha_not_significant']:15.4f} | {pair['strength']:12} |  {sign_symbol}")

# Візуалізація теплової карти кореляцій
plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
            square=True, fmt='.3f', cbar_kws={'shrink': 0.8})
plt.title(f'Теплова карта кореляцій {corr_name}\nміж скалярними змінними')
plt.tight_layout()
plt.show()

print("\nВИСНОВКИ ПО АНАЛІЗУ ПАРНИХ СТАТИСТИЧНИХ ЗВ'ЯЗКІВ:")
print("=" * 60)

significant_pairs = [p for p in pairs if p['significant']]
strong_pairs = [p for p in pairs if p['significant'] and abs(p['correlation']) > 0.5]
moderate_pairs = [p for p in pairs if p['significant'] and 0.3 <= abs(p['correlation']) <= 0.5]

print(
    f"1. З {len(pairs)} парних зв'язків статистично значущими є {len(significant_pairs)} ({len(significant_pairs) / len(pairs) * 100:.1f}%)")
print(f"2. Сильних значущих зв'язків (|r| > 0.5): {len(strong_pairs)}")
print(f"3. Помірних значущих зв'язків (0.3 ≤ |r| ≤ 0.5): {len(moderate_pairs)}")

if strong_pairs:
    print(
        f"4. Найсильніший парний зв'язок: {strong_pairs[0]['var1']} ↔ {strong_pairs[0]['var2']} (r = {strong_pairs[0]['correlation']:.3f})")

print(f"5. Використано коефіцієнт кореляції {corr_name} як найбільш відповідний")

# =============================================================================
# 4. АНАЛІЗ МНОЖИННИХ СТАТИСТИЧНИХ ЗВ'ЯЗКІВ
# =============================================================================

print("\n\n4. АНАЛІЗ ІСТОТНОСТІ МНОЖИННИХ СТАТИСТИЧНИХ ЗВ'ЯЗКІВ")
print("-" * 60)

multiple_results = {}

for target_var in selected_vars:
    independent_vars = [var for var in selected_vars if var != target_var]

    X = data[independent_vars]
    y = data[target_var]

    # Лінійна регресія для множинної кореляції
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)

    r_squared = r2_score(y, y_pred)

    multiple_r = np.sqrt(r_squared)

    # F-тест для значущості моделі (перевірка гіпотези H₀: R² = 0)
    n = len(y)
    k = len(independent_vars)
    f_statistic = (r_squared / k) / ((1 - r_squared) / (n - k - 1))
    f_pvalue = 1 - stats.f.cdf(f_statistic, k, n - k - 1)

    max_alpha_not_significant = f_pvalue

    multiple_results[target_var] = {
        'multiple_r': multiple_r,
        'r_squared': r_squared,
        'f_statistic': f_statistic,
        'f_pvalue': f_pvalue,
        'max_alpha_not_significant': max_alpha_not_significant,
        'significant': f_pvalue < 0.05,
        'independent_vars': independent_vars
    }

print("РЕЗУЛЬТАТИ МНОЖИННОГО КОРЕЛЯЦІЙНОГО АНАЛІЗУ:")
print("Залежна змінна   | Індекс кор. | R² (коеф. детерм.) | F-стат. | p-value  | Макс. α не знач. | Знач.")
print("-" * 105)

for var in selected_vars:
    res = multiple_results[var]
    sign_symbol = "✓" if res['significant'] else "✗"
    print(
        f"{var:16} | {res['multiple_r']:11.3f} | {res['r_squared']:17.3f} | {res['f_statistic']:7.2f} | {res['f_pvalue']:8.6f} | {res['max_alpha_not_significant']:15.6f} |  {sign_symbol}")

print("\nУПОРЯДКОВАНА ПОСЛІДОВНІСТЬ МНОЖИННИХ ЗВ'ЯЗКІВ (за спаданням істотності):")
print("=" * 90)

multiple_sorted = sorted(multiple_results.items(), key=lambda x: x[1]['multiple_r'], reverse=True)

print("№  Залежна змінна   | Індекс кор. | R²     | Пояснена дисперсія | Незалежні змінні")
print("-" * 90)

for i, (var, results) in enumerate(multiple_sorted, 1):
    vars_str = ", ".join(results['independent_vars'])
    explained_variance = results['r_squared'] * 100
    print(
        f"{i:2} {var:16} | {results['multiple_r']:11.3f} | {results['r_squared']:6.3f} | {explained_variance:17.1f}% | {vars_str}")

print("\nВИСНОВКИ ПО АНАЛІЗУ МНОЖИННИХ СТАТИСТИЧНИХ ЗВ'ЯЗКІВ:")
print("=" * 60)

significant_multiple = [var for var in selected_vars if multiple_results[var]['significant']]
strong_multiple = [var for var in selected_vars if multiple_results[var]['multiple_r'] > 0.7]
moderate_multiple = [var for var in selected_vars if 0.5 <= multiple_results[var]['multiple_r'] <= 0.7]

print(f"1. Усі {len(significant_multiple)} множинні зв'язки є статистично значущими (p < 0.05)")
print(f"2. Сильних множинних зв'язків (R > 0.7): {len(strong_multiple)}")
print(f"3. Помірних множинних зв'язків (0.5 ≤ R ≤ 0.7): {len(moderate_multiple)}")

if multiple_sorted:
    best_var = multiple_sorted[0][0]
    best_r = multiple_sorted[0][1]['multiple_r']
    best_r2 = multiple_sorted[0][1]['r_squared']
    print(f"4. Найсильніший множинний зв'язок: {best_var} (R = {best_r:.3f}, R² = {best_r2:.3f})")
    print(f"   Це означає, що {best_r2 * 100:.1f}% дисперсії '{best_var}' пояснюється іншими змінними")

# =============================================================================
# 5. ЗАГАЛЬНІ ВИСНОВКИ ТА ІНТЕРПРЕТАЦІЯ
# =============================================================================

print("\n\n5. ЗАГАЛЬНІ ВИСНОВКИ ТА ІНТЕРПРЕТАЦІЯ РЕЗУЛЬТАТІВ")
print("=" * 60)

print("📊 СТАТИСТИЧНІ ЗВ'ЯЗКИ МІЖ СКАЛЯРНИМИ ЗМІННИМИ:")
print(f"   • Аналізовано {len(selected_vars)} скалярні змінні: {', '.join(selected_vars)}")
print(f"   • Використано коефіцієнт кореляції {corr_name}")
print(f"   • Загалом виявлено {len(significant_pairs)} значущих парних зв'язків")

print("\n КЛЮЧОВІ ЗАКОНОМІРНОСТІ:")
if pairs_sorted:
    top_pair = pairs_sorted[0]
    print(f"   • Найсильніший парний зв'язок: {top_pair['var1']} ↔ {top_pair['var2']}")
    print(f"     (r = {top_pair['correlation']:.3f}, {top_pair['strength']})")

if multiple_sorted:
    top_multiple = multiple_sorted[0]
    print(f"   • Найкраще прогнозується: {top_multiple[0]} (R² = {top_multiple[1]['r_squared']:.3f})")

print("\n ПРАКТИЧНЕ ЗАСТОСУВАННЯ:")
print("   • Виявлені статистичні зв'язки дозволяють краще зрозуміти взаємозалежність характеристик")
print("   • Результати можуть бути використані для побудови прогностичних моделей")
print("   • Сильні зв'язки вказують на можливі причинно-наслідкові взаємозв'язки")

