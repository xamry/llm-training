### LLM fine-tuning Experiments

#### Experiment 1: Loading a pre-trained model
cd fine_tuning
uv run python baseline.py

Prompt: In business intelligence, a dashboard is
Generated: In business intelligence, a dashboard is an important tool for the company to understand how customers are using their data.
The new feature will allow users to track and analyze customer behavior in real time by analyzing user activity on various websites or services that use it as part of its analytics platform (

Prompt: A data warehouse is
Generated: A data warehouse is a place where you can find and store your information.
The site has been used for over 20 years, but it's still not complete yet! We're working on adding more features to the website as we get closer to our goal of making this

Prompt: Software testing is
Generated: Software testing is a great way to test your software.
The following tests are designed for you:

#### Experiment 2: Fine-tuning the model (time taken: 39 seconds)
uv run python finetune.py

Before fine-tuning:
Training loss:   4.3522
Validation loss: 4.8333

During fine-tuning:
Epoch 1/3 | Training loss: 4.4009 | Validation loss: 4.5464
Epoch 2/3 | Training loss: 3.8823 | Validation loss: 4.3933
Epoch 3/3 | Training loss: 3.5391 | Validation loss: 4.3306

After fine-tuning:
Training loss:   3.2202
Validation loss: 4.3306

#### Experiment 3: Testing the fine-tuned model
uv run python inference.py

Prompt: In business intelligence, a dashboard is
Generated: In business intelligence, a dashboard is an important tool in identifying and managing data. It helps companies understand how to manage information better than other systems or services that are designed for specific purposes.

Prompt: A data warehouse is
Generated: A data warehouse is a database of information about business processes, operations and customer relationships. It provides insights into the performance of products or services that are performed in real-time using automated systems such as analytics tools to identify trends across different industries (e: product orders).

Prompt: Software testing is
Generated: Software testing is a process that involves evaluating the performance of software changes, and identifying issues.

Result: The fine-tuned model is generally producing more relevant domain-specific continuations.

### Experiment 4 : Instruction fine-tuning
uv run python instruction_finetune.py

Training examples: 18
Validation examples: 4

Before instruction fine-tuning:
Training loss:   2.9831
Validation loss: 3.6675

Starting instruction fine-tuning...
Epoch 1/3 | Training loss: 3.1000 | Validation loss: 3.5139
Epoch 2/3 | Training loss: 2.7162 | Validation loss: 3.4405
Epoch 3/3 | Training loss: 2.4648 | Validation loss: 3.4465

Fine-tuning time: 46.4 seconds

### Experiment 5 : Testing the Instruction following

uv run python instruction_inference.py

Note: Last question is intentionally unfamiliar 

Enter your question (or 'exit'): What is a data warehouse?

Response:
A Data Warehouse (DDW) provides information about the business operations and processes of an enterprise. It helps organizations identify trends, analyze changes in performance or improve customer experience by providing insights into key metrics such as product quality, availability and profitability.

Enter your question (or 'exit'): Explain the difference between ETL and ELT.

Response:
ETLS is a data processing system that stores information about objects, processes or entities in its database of structured documents (e-mail addresses, credit card numbers) with high accuracy when compared to traditional databases such as Microsoft Excelsior.

Enter your question (or 'exit'): What is a smoke test in software testing?

Response:
A smoke test consists of two steps. It checks whether the source code has changed, changes or modified since it was first published on GitHub under an MIT license (MIT). The tests are performed by inspecting if any change to existing files had been made before they were added into production systems and then performing additional analyses after revisions have occurred for compatibility reasons.

Enter your question (or 'exit'): What is a semantic layer in business intelligence?

Response:
A semantic layer consists of two components. It stores information about the context, its contents and how it relates to other aspects of an organization or service (e-commerce). A schema provides insights into key elements such as customer behavior, product performance, sales strategy, pricing structure etc.

Enter your question (or 'exit'): How does change data capture work?

Response:
Data captures are stored in a format that is consistent with the original source. It can be used to store information such as location, date and time of birth or other important characteristics like age, sex, occupation, education level, marital status (e-mail address), gender, country of origin; business history, financial statements, credit scores etc.

Enter your question (or 'exit'): exit

