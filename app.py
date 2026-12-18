    if DATA_PATH.exists():
        try:
            data = pd.read_csv(DATA_PATH)

            if {"text", "spam"}.issubset(data.columns):
                total = len(data)
                spam_count = int((data["spam"] == 1).sum())
                normal_count = int((data["spam"] == 0).sum())

                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Total emails", f"{total:,}")
                metric2.metric("Spam emails", f"{spam_count:,}")
                metric3.metric("Normal emails", f"{normal_count:,}")

                chart_col, sample_col = st.columns([1, 1], gap="large")

                with chart_col:
                    st.markdown("#### Spam distribution")
                    if CHART_PATH.exists():
                        st.image(str(CHART_PATH), use_container_width=True)
                    else:
                        distribution = (
                            data["spam"]
                            .map({0: "Normal Email", 1: "Spam"})
                            .value_counts()
                        )
                        st.bar_chart(distribution)

                with sample_col:
                    st.markdown("#### Dataset sample")
                    st.dataframe(data[["text", "spam"]].head(10), use_container_width=True, hide_index=True)
            else:
                st.warning("The CSV must contain the columns: text and spam.")
                st.write("Available columns:", list(data.columns))
        except Exception as exc:
            st.error(f"Could not read spam_emails.csv: {exc}")
    else:
        st.info("spam_emails.csv was not found. Email detection still works without it.")

    st.markdown("---")
    st.markdown("### Model information")
    st.write("**Saved model:** `spam_pipeline.pkl`")
    st.write("**Pipeline steps:** TF-IDF Vectorizer → Logistic Regression")
    st.write("**Training split:** 80% training / 20% testing")
    st.write("**Random state:** 42")
    st.write("**Stratification:** enabled")
    st.caption("These settings are taken from the project's Spam_Filter.ipynb notebook.")
