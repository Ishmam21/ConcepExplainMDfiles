# NumPy reshape · Where does each row end?

> **The idea that clicked:** “So in `reshape(a, b)`, once each group of `b` values is finished, it starts a new row?” **Yes.** With NumPy’s default order, read the values in sequence. Put the first `b` in row one, the next `b` in row two, and keep going until you have `a` rows.

## 1 · Watch the row break move

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5, 6])
x.reshape(2, 3)  # [[1, 2, 3], [4, 5, 6]]
x.reshape(3, 2)  # [[1, 2], [3, 4], [5, 6]]
```

Six values either way. Changing the **second number** moves the row break. Assign the result to a variable when you want to use the new shape.

## 2 · Read a shape from the outside in

Your two schools each supplied this table. Each row holds one person’s marks.

| Person | Q1 Math | Q1 English | Q1 Science | Q2 Math | Q2 English | Q2 Science |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 90 | 80 | 70 | 95 | 81 | 78 |
| 2 | 80 | 99 | 98 | 96 | 74 | 88 |

```python
school = [[90, 80, 70, 95, 81, 78],
          [80, 99, 98, 96, 74, 88]]
X = np.array([school, school])  # Same marks in both example schools

X.shape        # (2, 2, 6) → schools, people per school, marks per person
X[0].shape     # (2, 6)    → first school's table
X[0, 0].shape  # (6,)      → first person's six marks
X[0, 0, 3]     # 95        → first person's Q2 math mark
```

The tuple tells you how many entries each axis has. You know what the axes **mean** from how the data was built. Here the two axes of size 2 represent different things.

## 3 · One person per row or one school per row?

**Follow the first row.** School 1, Person 1 contributes six consecutive marks. The seventh mark belongs to School 1, Person 2.

```python
people = X.reshape(4, 6)
people[0]  # [90, 80, 70, 95, 81, 78] → stop after Person 1
people[1]  # [80, 99, 98, 96, 74, 88] → Person 2 starts here

schools = X.reshape(2, 12)
schools[0]  # [90, 80, 70, 95, 81, 78, 80, 99, 98, 96, 74, 88]
            # Both people fit before the row ends → one whole school
```

For a model predicting **each person’s final mark**, use `people`. Its four rows match four target marks in the same person order. Its six columns are features. Column zero always means Q1 math, so the model can compare that feature across people.

## 4 · One subject per row

**Math marks occur every third value.** A direct `X.reshape(3, 8)` would put the first eight consecutive marks together, mixing subjects. First make the three subjects into three columns.

```python
by_quiz = X.reshape(-1, 3)  # 8 quiz attempts × 3 subjects
# First row:  [90, 80, 70]   Person 1, Quiz 1
# Second row: [95, 81, 78]   Person 1, Quiz 2

by_subject = by_quiz.T      # Transpose: each column becomes a row
# Math:    [90, 95, 80, 96, 90, 95, 80, 96]
# English: [80, 81, 99, 74, 80, 81, 99, 74]
# Science: [70, 78, 98, 88, 70, 78, 98, 88]
```

**Why does this work?** In the quiz table, reading **across** the first row gives math, English, science. Reading **down** the first column gives math every time. Transposing turns that first column into the math row.

## 5 · Follow the axes with transpose

The same subject table can be built while naming every axis. The numbers in `transpose` tell NumPy which **old axis** goes in each new position.

```python
q = X.reshape(2, 2, 2, 3)
# Old axis:    0       1      2      3
# Meaning:   school  person  quiz  subject

s = q.transpose(3, 0, 1, 2)  # subject, school, person, quiz
by_subject = s.reshape(3, 8) # 8 marks per subject row
```

For **one row per person per subject**, keep school and person first. Move quiz last so the two quiz marks sit side by side.

```python
pairs = q.transpose(0, 1, 3, 2).reshape(-1, 2)
pairs[:3]  # First person's rows: [[90, 95], [80, 81], [70, 78]]
```

## 6 · What does −1 mean?

| Expression | Read it as | Result for the schools example |
|---|---|---|
| `X.reshape(-1, 6)` | Fill six columns and work out the rows | 24 ÷ 6 = 4 rows |
| `X.reshape(2, -1)` | Make two rows and work out the columns | 24 ÷ 2 = 12 columns |
| `X.shape[-1]` | Read the last entry of the shape tuple | 6 |

You can leave **one** dimension for NumPy to infer. The old and new dimensions must multiply to the same total. For 24 marks, `reshape(5, -1)` fails because 24 cannot fill five equal rows.

## 7 · Back to MNIST

```python
from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train.shape  # (60000, 28, 28)
y_train.shape  # (60000,)

X_flat = X_train.reshape(-1, 28 * 28)
X_flat.shape   # (60000, 784)
```

**Where should a row end?** After one image. Its 28 pixel rows each contain 28 pixels, so the row break goes after 784 values. Row zero in `X_flat` contains the pixels of image zero and pairs with label `y_train[0]`.

**Why the paired parentheses?** The loader returns two pairs, one for training and one for testing. Python unpacks them according to that structure. When splitting your own features and labels with scikit-learn, the function returns four items in a different order.

```python
from sklearn.model_selection import train_test_split

# Given your own features X and corresponding targets y:
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
```

## Flashcards · Cover the right column

| Ask yourself | Recall |
|---|---|
| What does the second number in `reshape(a, b)` control? | A new row starts after every b values. |
| How do I recognize a person’s row? | Count one person’s consecutive values. Here it’s six. |
| Why does twelve make a school row? | Two people from the same school appear consecutively, each with six marks. |
| What if the values I want are spaced apart? | Expose their axis, then transpose. For subjects, make three columns and turn them into rows. |
| What does a model get from flattening an image? | One example per row, with one feature per pixel position. |
| How do I check my reasoning? | Predict the exact values of the first row and the first value of the next row. Compare with the array. |
