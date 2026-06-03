mydata <- read.csv("serie154R.csv", sep = ",", header = TRUE)

th <- nrow(mydata) - 5

library(forecast)

z <- ts(mydata[1:th, 2], start = 1, frequency = 1)

fit <- nnetar(z)

fc <- forecast(fit, h = 5)
print(fc)

test_data <- mydata[(th + 1):nrow(mydata), 2]

accuracy(fc, test_data)
