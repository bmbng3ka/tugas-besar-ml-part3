const { createApp } = Vue;

createApp({
  data() {
    return {
      health: {
        model_loaded: false,
        model_file: "",
        metrics: null,
      },
      form: {
        Distance_km: 4.5,
        Order_Hour: 12,
        Estimated_Prep_Time: 18,
        Estimated_Delivery_Time: 32,
        Weather: "Clear",
        Traffic_Level: "Medium",
        Payment_Method: "E-Wallet",
        Prev_Cancellations: 0,
        Order_Value_IDR: 85000,
      },
      loading: false,
      errorMsg: "",
      result: null,
      history: [],
    };
  },
  mounted() {
    this.fetchHealth();
  },
  methods: {
    async fetchHealth() {
      try {
        const res = await fetch("/api/health");
        this.health = await res.json();
      } catch (err) {
        this.health.model_loaded = false;
      }
    },
    applyPreset(level) {
      this.errorMsg = "";
      if (level === "low") {
        this.form = {
          Distance_km: 2.2,
          Order_Hour: 15,
          Estimated_Prep_Time: 12,
          Estimated_Delivery_Time: 22,
          Weather: "Clear",
          Traffic_Level: "Low",
          Payment_Method: "E-Wallet",
          Prev_Cancellations: 0,
          Order_Value_IDR: 75000,
        };
      } else if (level === "medium") {
        this.form = {
          Distance_km: 8.5,
          Order_Hour: 12,
          Estimated_Prep_Time: 25,
          Estimated_Delivery_Time: 48,
          Weather: "Cloudy",
          Traffic_Level: "Medium",
          Payment_Method: "COD",
          Prev_Cancellations: 1,
          Order_Value_IDR: 120000,
        };
      } else {
        this.form = {
          Distance_km: 15.8,
          Order_Hour: 19,
          Estimated_Prep_Time: 35,
          Estimated_Delivery_Time: 85,
          Weather: "Stormy",
          Traffic_Level: "High",
          Payment_Method: "COD",
          Prev_Cancellations: 3,
          Order_Value_IDR: 210000,
        };
      }
    },
    riskClass(level) {
      if (level === "Tinggi") return "high";
      if (level === "Sedang") return "medium";
      return "low";
    },
    async submitPrediction() {
      this.loading = true;
      this.errorMsg = "";
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(this.form),
        });
        const data = await res.json();
        if (!res.ok) {
          this.errorMsg = data.detail || "Terjadi kesalahan validasi input.";
          return;
        }
        this.result = data;
        this.history.unshift({
          timestamp: new Date().toLocaleTimeString("id-ID"),
          input: { ...this.form },
          output: data,
        });
        if (this.history.length > 10) {
          this.history.pop();
        }
      } catch (err) {
        this.errorMsg = "Gagal terhubung ke backend FastAPI.";
      } finally {
        this.loading = false;
      }
    },
  },
}).mount("#app");
