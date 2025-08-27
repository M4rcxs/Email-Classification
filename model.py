# model.py
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

MODEL_NAME = "distilbert-base-multilingual-cased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2) 

train_data = [
    # Português - Produtivo
    {"text": "Erro no acesso ao sistema", "label": 1},
    {"text": "Não consigo logar no portal", "label": 1},
    {"text": "Preciso atualizar o documento enviado", "label": 1},
    {"text": "Solicito retorno sobre minha solicitação #1234", "label": 1},
    {"text": "Problema com o faturamento do mês passado", "label": 1},
    {"text": "Por favor, verifiquem o status do meu pedido", "label": 1},
    {"text": "Preciso de atualização sobre o ticket #5678", "label": 1},
    {"text": "Há um erro no relatório enviado ontem", "label": 1},
    # Português - Improdutivo
    {"text": "Obrigado pelo suporte prestado", "label": 0},
    {"text": "Agradeço a atenção de todos", "label": 0},
    {"text": "Feliz Natal e próspero Ano Novo", "label": 0},
    {"text": "Parabéns pelo excelente trabalho", "label": 0},
    {"text": "Abraços e até breve", "label": 0},
    {"text": "Agradeço pelo acompanhamento do caso anterior", "label": 0},
    {"text": "Obrigado pelo suporte na última solicitação", "label": 0},
    {"text": "Feliz Ano Novo! Obrigado pelo acompanhamento do caso", "label": 0},
    # Inglês - Produtivo
    {"text": "Cannot access the system since yesterday", "label": 1},
    {"text": "Please update the document sent last week", "label": 1},
    {"text": "I need feedback on ticket #4821", "label": 1},
    {"text": "There is an error in my account login", "label": 1},
    {"text": "Please check the invoice for last month", "label": 1},
    {"text": "Kindly provide the latest report for review", "label": 1},
    {"text": "I am unable to complete the task assigned", "label": 1},
    {"text": "Requesting update on the pending issue", "label": 1},
    # Inglês - Improdutivo
    {"text": "Thank you for your help", "label": 0},
    {"text": "I appreciate your support", "label": 0},
    {"text": "Merry Christmas and Happy New Year", "label": 0},
    {"text": "Congrats on your success", "label": 0},
    {"text": "Best regards and cheers", "label": 0},
    {"text": "Thanks for following up on the previous ticket", "label": 0},
    {"text": "I appreciate your help with the last request", "label": 0},
    {"text": "Happy New Year! Thanks for the assistance", "label": 0},
]

train_dataset = Dataset.from_list(train_data)

def tokenize(batch):
    return tokenizer(batch["text"], padding=True, truncation=True)

train_dataset = train_dataset.map(tokenize, batched=True)
train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

training_args = TrainingArguments(
    output_dir="./trained_model",
    per_device_train_batch_size=2,  
    num_train_epochs=2,             
    save_strategy="epoch",
    logging_steps=5,
    learning_rate=2e-5,
    weight_decay=0.01,
    remove_unused_columns=False,
    fp16=False                       
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset
)

trainer.train()
trainer.save_model("./trained_model")
tokenizer.save_pretrained("./trained_model")

print("✅ Treinamento concluído. Modelo salvo em './trained_model'")
