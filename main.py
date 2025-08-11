import itertools
import jsonlines
import pandas
import pathlib
import scipy
import sklearn
import sklearn.ensemble
import sklearn.metrics
import sklearn.preprocessing

ROOT = pathlib.Path('Flint2025-sparse')

domains = pandas.read_csv('domains.csv')
d2c = {r['domain']:r['category'] for _, r in domains.iterrows()}

train = [3, 4]
test = [5]

train = list(itertools.chain.from_iterable(map(lambda i: jsonlines.open(ROOT/f'{i}.jsonl', 'r'), train)))
test = list(itertools.chain.from_iterable(map(lambda i: jsonlines.open(ROOT/f'{i}.jsonl', 'r'), test)))

print(len(train))
print(len(test))

def make_x(records, vocab_reverse_lookup):
	M = len(records)
	N = len(vocab_reverse_lookup)
	i = list()
	j = list()

	for row, record in enumerate(records):
		for address in record['addresses']:
			column = vocab_reverse_lookup[address]
			i.append(row)
			j.append(column)

	data = [1 for _ in i]

	x = scipy.sparse.coo_matrix((data, (i, j)), shape=(M,N))
	return x

def make_y(records, domain_to_category):
	y = list()
	for record in records:
		domain = record['domain']
		category = domain_to_category[domain]
		y.append(category)
	return y

vocab = set()
for records in train, test:
	for record in records:
		vocab.update(set(record['addresses']))
vocab = sorted(list(vocab))
a2i = {a: i for i, a in enumerate(vocab)}

train_x = make_x(train, a2i)
train_y = make_y(train, d2c)
test_x = make_x(test, a2i)
test_y = make_y(test, d2c)

label_encoder = sklearn.preprocessing.LabelEncoder()
label_encoder.fit(train_y)
train_y = label_encoder.transform(train_y)
test_y = label_encoder.transform(test_y)

clf = sklearn.ensemble.RandomForestClassifier(n_jobs=-1)
clf.fit(train_x, train_y)
print(clf.score(test_x, test_y))
