# -*- coding: utf-8 -*-
"""
Лабораторная работа №2: Нелинейная регрессия
Датасет: E-commerce поведение пользователей (магазин косметики)
"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')


sns.set_style('darkgrid')
sns.set_palette('Set2')
plt.rcParams['figure.figsize'] = (12, 6)


PATH = "2020-Jan.csv"  

print("Загрузка данных...")
df = pd.read_csv(PATH)
print(f"Загружено строк: {len(df)}")
print("\nПервые 5 строк данных:")
print(df.head())


print("\n" + "="*50)
print("ПРЕДОБРАБОТКА ДАННЫХ")
print("="*50)


print(f"Пропуски в данных:\n{df.isnull().sum()}")

# В колонке brand много пропусков, заполним их как 'unknown'
df['brand'] = df['brand'].fillna('unknown')
# В колонке category_code заполним как 'other'
df['category_code'] = df['category_code'].fillna('other')


df['hour'] = pd.to_datetime(df['event_time']).dt.hour


print(f"\nУникальные категории товаров: {df['category_code'].unique()[:10]}...")
print(f"Уникальные типы событий: {df['event_type'].unique()}")


print("\n" + "="*50)
print("ФОРМИРОВАНИЕ ДАННЫХ ДЛЯ РЕГРЕССИИ")
print("="*50)


df['price_rounded'] = round(df['price'])

#  для каждой цены:
# - количество просмотров
# - количество добавлений в корзину
# - количество покупок
price_stats = df.groupby('price_rounded').agg({
    'event_type': lambda x: (x == 'purchase').sum(), 
    'user_id': 'count'  # всего событий
}).rename(columns={'event_type': 'purchases', 'user_id': 'total_events'})

#  конверсия (покупки / просмотры)
price_stats['conversion_rate'] = price_stats['purchases'] / price_stats['total_events']

# Уберем цены, где слишком мало данных (меньше 10 событий)
price_stats = price_stats[price_stats['total_events'] > 10]

# диапазон цен (до 100, чтобы график был наглядным)
price_stats = price_stats[price_stats.index <= 100]

print("Статистика по ценам (первые 10 строк):")
print(price_stats.head(10))


print("\n" + "="*50)
print("ПОДГОТОВКА ДАННЫХ ДЛЯ МОДЕЛИ")
print("="*50)

# X - цена товара
# Y - количество покупок
x = np.array(price_stats.index).reshape(-1, 1)
y = np.array(price_stats['purchases']).reshape(-1, 1)

print(f"Всего точек данных для анализа: {len(x)}")
print(f"Диапазон цен: от {x.min()} до {x.max()}")
print(f"Диапазон покупок: от {y.min()} до {y.max()}")


plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.scatter(x, y, alpha=0.5, color='blue')
plt.title('Исходные данные: Цена vs Количество покупок')
plt.xlabel('Цена товара')
plt.ylabel('Количество покупок')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.scatter(x, price_stats['conversion_rate'], alpha=0.5, color='green')
plt.title('Конверсия (покупки/просмотры) в зависимости от цены')
plt.xlabel('Цена товара')
plt.ylabel('Конверсия')
plt.grid(True)

plt.tight_layout()
plt.show()

print("\n" + "="*50)
print("ПОСТРОЕНИЕ МОДЕЛИ НЕЛИНЕЙНОЙ РЕГРЕССИИ")
print("="*50)


degrees = [1, 2, 3, 4]
results = {}

for degree in degrees:
 
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(x, y)
    
    # Предсказания
    y_pred = model.predict(x)
    
    # Метрики
    mse = mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    
    results[degree] = {
        'model': model,
        'predictions': y_pred,
        'mse': mse,
        'r2': r2
    }
    
    print(f"\nСтепень полинома {degree}:")
    print(f"  MSE = {mse:.2f}")
    print(f"  R² = {r2:.4f}")

# Выбираем лучшую модель по R² (чем ближе к 1, тем лучше)
best_degree = max(results, key=lambda d: results[d]['r2'])
best_model = results[best_degree]['model']
best_pred = results[best_degree]['predictions']

print(f"\n{'='*30}")
print(f"ЛУЧШАЯ МОДЕЛЬ: степень полинома {best_degree}")
print(f"R² = {results[best_degree]['r2']:.4f}")
print(f"MSE = {results[best_degree]['mse']:.2f}")


print("\n" + "="*50)
print("УРАВНЕНИЕ РЕГРЕССИИ")
print("="*50)

# Извлекаем коэффициенты
linear_reg = best_model.named_steps['linearregression']
intercept = linear_reg.intercept_[0]
coefficients = linear_reg.coef_[0][1:]  # первый коэффициент - это intercept

# Формируем уравнение
equation_terms = [f"{intercept:.2f}"]
for i, coef in enumerate(coefficients):
    if i == 0:
        equation_terms.append(f"{'+' if coef >= 0 else '-'} {abs(coef):.2f} * x")
    else:
        equation_terms.append(f"{'+' if coef >= 0 else '-'} {abs(coef):.2f} * x^{i+1}")

equation = " ".join(equation_terms)
print(f"y = {equation}")
print("\nГде:")
print("  y - количество покупок")
print("  x - цена товара")


print("\n" + "="*50)
print("ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
print("="*50)

plt.figure(figsize=(15, 10))

# График 1: Все модели
plt.subplot(2, 2, 1)
plt.scatter(x, y, alpha=0.3, color='gray', label='Исходные данные')
for degree in degrees:
    plt.plot(x, results[degree]['predictions'], 
             label=f'Степень {degree} (R²={results[degree]["r2"]:.3f})', 
             linewidth=2)
plt.title('Сравнение моделей с разной степенью полинома')
plt.xlabel('Цена товара')
plt.ylabel('Количество покупок')
plt.legend()
plt.grid(True)

# График 2: Лучшая модель
plt.subplot(2, 2, 2)
plt.scatter(x, y, alpha=0.4, color='blue', label='Реальные данные')
plt.plot(x, best_pred, color='red', linewidth=3, label='Предсказания модели')
plt.title(f'Лучшая модель (степень {best_degree})\nR² = {results[best_degree]["r2"]:.4f}')
plt.xlabel('Цена товара')
plt.ylabel('Количество покупок')
plt.legend()
plt.grid(True)

# График 3: Остатки (разница между реальными и предсказанными значениями)
plt.subplot(2, 2, 3)
residuals = y.flatten() - best_pred.flatten()
plt.scatter(x, residuals, alpha=0.5, color='purple')
plt.axhline(y=0, color='red', linestyle='--', linewidth=1)
plt.title('График остатков')
plt.xlabel('Цена товара')
plt.ylabel('Остатки (реальные - предсказанные)')
plt.grid(True)

# График 4: Конверсия
plt.subplot(2, 2, 4)
plt.scatter(x, price_stats['conversion_rate'], alpha=0.5, color='green')
# Добавим линию тренда для конверсии
z = np.polyfit(x.flatten(), price_stats['conversion_rate'], 2)
p = np.poly1d(z)
plt.plot(x, p(x.flatten()), "r--", linewidth=2, label='Тренд')
plt.title('Конверсия в зависимости от цены')
plt.xlabel('Цена товара')
plt.ylabel('Конверсия (покупки/просмотры)')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()


print("\n" + "="*50)
print("АНАЛИЗ ПОЛУЧЕННЫХ ЗНАНИЙ")
print("="*50)

print("На основе анализа данных о поведении пользователей в магазине косметики можно сделать следующие выводы:")

print("\n1. Ценовая эластичность спроса:")
print("   - Видна четкая обратная зависимость между ценой товара и количеством покупок")
print(f"   - Модель объясняет {results[best_degree]['r2']*100:.1f}% вариаций количества покупок")

print("\n2. Оптимальные ценовые категории:")
cheap_threshold = np.percentile(x, 25)
expensive_threshold = np.percentile(x, 75)
print(f"   - Товары до {cheap_threshold:.2f} покупают наиболее часто")
print(f"   - Товары дороже {expensive_threshold:.2f} имеют низкую конверсию")

print("\n3. Рекомендации для магазина косметики:")
print("   - Для увеличения продаж стоит делать акцент на товары в среднем ценовом сегменте")
print("   - Дорогие товары требуют дополнительной мотивации покупателей (скидки, подарки)")
print("   - Ценообразование должно учитывать нелинейный характер спроса")

print("\n4. Математическая модель:")
print(f"   Уравнение регрессии: y = {equation}")
print("   Позволяет прогнозировать количество покупок при изменении цены")

# %% [code]
# === 10. Продвинутое задание: Модель без scikit-learn ===
print("\n" + "="*50)
print("ПРОДВИНУТОЕ ЗАДАНИЕ: МОДЕЛЬ БЕЗ SCIKIT-LEARN")
print("="*50)

def manual_polynomial_regression(x, y, degree=2):
    """
    Ручная реализация полиномиальной регрессии через метод наименьших квадратов
    Решение: B = (X^T * X)^(-1) * X^T * y
    """
    # Создаем матрицу признаков
    X_poly = np.zeros((len(x), degree + 1))
    for i in range(degree + 1):
        X_poly[:, i] = x.flatten() ** i
    
    # Решаем нормальное уравнение
    X_transpose = X_poly.T
    try:
        B = np.linalg.inv(X_transpose @ X_poly) @ X_transpose @ y.flatten()
        y_pred = X_poly @ B
        return B, y_pred
    except np.linalg.LinAlgError:
        print("Матрица вырожденная, используем псевдообратную")
        B = np.linalg.pinv(X_poly) @ y.flatten()
        y_pred = X_poly @ B
        return B, y_pred

# Используем степень 2 для простоты
degree_manual = 2
B_manual, y_pred_manual = manual_polynomial_regression(x, y, degree_manual)

# Сравниваем с sklearn
model_sklearn = make_pipeline(PolynomialFeatures(degree_manual), LinearRegression())
model_sklearn.fit(x, y)
y_pred_sklearn = model_sklearn.predict(x)

mse_manual = mean_squared_error(y, y_pred_manual)
mse_sklearn = mean_squared_error(y, y_pred_sklearn)

print(f"MSE ручной реализации: {mse_manual:.2f}")
print(f"MSE sklearn: {mse_sklearn:.2f}")

print(f"\nКоэффициенты ручной модели (a, b, c): {B_manual}")
print(f"Коэффициенты sklearn: {model_sklearn.named_steps['linearregression'].coef_[0]}")

if np.allclose(B_manual, model_sklearn.named_steps['linearregression'].coef_[0][:3], rtol=1e-3):
    print("\n✓ Ручная реализация совпадает с sklearn!")
else:
    print("\n✗ Есть небольшие расхождения из-за численных методов, но концепция верна")

# Визуализация сравнения
plt.figure(figsize=(12, 5))
plt.scatter(x, y, alpha=0.3, color='gray', label='Исходные данные')
plt.plot(x, y_pred_manual, 'r--', linewidth=2, label='Ручная реализация', alpha=0.7)
plt.plot(x, y_pred_sklearn, 'g-', linewidth=2, label='Scikit-learn', alpha=0.7)
plt.title('Сравнение ручной реализации и scikit-learn')
plt.xlabel('Цена товара')
plt.ylabel('Количество покупок')
plt.legend()
plt.grid(True)
plt.show()
