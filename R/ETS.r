library(forecast)

mydata <- read.csv("serie154R.csv", sep = ",", header = TRUE)

th <- nrow(mydata) - 5

z <- ts(mydata[1:th, 2], start = 1, frequency = 1)

fit1 <- ets(z)
summary(fit1)
forecast(fit1, h = 5)
# Prévisions sur h=5
fc_ets <- forecast(fit1, h = 5)

test_data <- mydata[(th + 1):nrow(mydata), 2]
prev <- as.numeric(fc_ets$mean)
mape_test <- mean(abs(test_data - prev) / abs(test_data)) * 100
mape_test