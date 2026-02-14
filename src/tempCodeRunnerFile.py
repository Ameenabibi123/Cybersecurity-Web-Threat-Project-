plt.figure(figsize=(10,6))
sns.countplot(y='src_ip_country_code', data=df)
plt.title("Traffic by Country")
plt.show()