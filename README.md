# Домашнее задание №2 — Kaggle Spaceship Titanic

## Соревнование
**(https://www.kaggle.com/c/spaceship-titanic)**  

Бинарная классификация: предсказать, был ли пассажир транспортирован в другое измерение  
(таргет: `Transported`).

**Метрика оценки:** Accuracy

---

## Результат

- **Public Score:** 0.8057  
- **Место в лидерборде:** топ 21% (на момент сдачи)  

![alt text](image.png)

Скриншот с Kaggle, подтверждающий результат (username и score видны), приложен в репозитории.

---

# Описание подхода

## 1. Baseline (первая итерация)

**Предобработка:**
- Заполнение пропусков медианой / модой  
- Удаление неинформативных признаков (`PassengerId`, `Name`, `Cabin`)  

**Модели:**
- `LogisticRegression`
- `RandomForest` (параметры по умолчанию)

**Результат:** 0.796  
(простое заполнение и базовая модель)

---

## 2. Улучшения (итерации)

### Feature Engineering

Из `PassengerId` выделены:
- `Group` — номер группы  
- `Number` — номер в группе  

Из `Cabin` выделены:
- `Deck`
- `Cabin_num`
- `Side`

Созданы новые признаки:

- `TotalSpending` — сумма всех трат (`RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`)
- `HasSpending` — были ли траты (0/1)
- `GroupSize` — размер группы пассажиров
- `IsAlone` — путешествует ли пассажир один
- `AgeGroup` — возрастная категория (`Child`, `Teen`, `Adult`, `Senior`)

Учтена логика криосна:
- Для пассажиров в `CryoSleep` все траты обнулены

---

### Предобработка

- Пропуски заполнялись внутри группы (`Group`), если возможно, иначе общей статистикой
- Категориальные признаки — `OneHotEncoding`
- Числовые признаки — `StandardScaler`

---

### Модели и подбор гиперпараметров

Обучены модели:
- `LogisticRegression`
- `DecisionTree`
- `RandomForest`
- `GradientBoosting`
- `XGBoost`

Для `RandomForest`, `GradientBoosting`, `XGBoost` выполнен `GridSearchCV`
с 5-кратной кросс-валидацией.

Для `XGBoost` добавлена регуляризация:
- `reg_alpha`
- `reg_lambda`

---

### Ансамбли

- `VotingClassifier` (soft voting):
  - RandomForest_tuned
  - GradientBoosting_tuned
  - XGBoost_tuned

- `StackingClassifier`
  - базовые модели
  - финальный estimator — LogisticRegression

---

## 3. Финальное решение

Лучшей моделью по результатам валидации оказался  
**RandomForest**
